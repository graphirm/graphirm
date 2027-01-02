use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use petgraph::stable_graph::{NodeIndex, StableGraph};
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::params;

use petgraph::Direction;

use crate::edges::{EdgeId, EdgeType, GraphEdge};
use crate::error::GraphError;
use crate::nodes::{GraphNode, NodeId, NodeType};

type AgentNodesCacheEntry = (Vec<(GraphNode, crate::nodes::AgentData)>, Instant);

pub struct GraphStore {
    pool: Pool<SqliteConnectionManager>,
    graph: Arc<RwLock<StableGraph<NodeId, EdgeId>>>,
    node_indices: Arc<RwLock<HashMap<NodeId, NodeIndex>>>,
    node_cache: Arc<RwLock<HashMap<NodeId, (GraphNode, Instant)>>>,
    agent_nodes_cache: Arc<RwLock<Option<AgentNodesCacheEntry>>>,
}

const NODE_CACHE_TTL: Duration = Duration::from_secs(60);
const AGENT_NODES_CACHE_TTL: Duration = Duration::from_secs(30);

/// Result of [`GraphStore::import_from`]: counts of nodes and edges that were
/// added or skipped.
#[derive(Debug, Clone, Default)]
pub struct ImportCounts {
    /// Nodes newly inserted into this store.
    pub nodes_added: u64,
    /// Nodes that already existed (same id) in this store.
    pub nodes_skipped: u64,
    /// Edges newly inserted into this store.
    pub edges_added: u64,
    /// Edges that already existed or whose source/target was absent from both databases.
    pub edges_skipped: u64,
}

/// One hit from [`GraphStore::search_reply_pieces`].
#[derive(Debug, Clone)]
pub struct ReplyPieceHit {
    /// The `reply_part` or `reply_line` Content node.
    pub node: GraphNode,
    /// The part's kind (for a line, its parent part's kind), when known.
    pub kind: Option<String>,
    /// The reply node the piece belongs to, when the `Contains` chain is intact.
    pub reply_id: Option<NodeId>,
}

impl GraphStore {
    pub fn open(path: &str) -> Result<Self, GraphError> {
        // Set WAL journal mode once on a single connection before the pool is built,
        // avoiding concurrent PRAGMA journal_mode contention across new pool connections.
        {
            let conn = rusqlite::Connection::open(path)?;
            conn.execute_batch("PRAGMA journal_mode=WAL;")?;
        }

        let manager = SqliteConnectionManager::file(path).with_init(|conn| {
            conn.busy_timeout(Duration::from_secs(5))?;
            conn.execute_batch("PRAGMA foreign_keys=ON;")?;
            Ok(())
        });
        let pool = Pool::builder()
            .max_size(16)
            .connection_timeout(Duration::from_secs(5))
            .build(manager)
            .map_err(GraphError::Pool)?;

        let store = Self {
            pool,
            graph: Arc::new(RwLock::new(StableGraph::new())),
            node_indices: Arc::new(RwLock::new(HashMap::new())),
            node_cache: Arc::new(RwLock::new(HashMap::new())),
            agent_nodes_cache: Arc::new(RwLock::new(None)),
        };
        store.init_schema()?;
        store.rebuild_graph()?;
        Ok(store)
    }

    pub fn open_memory() -> Result<Self, GraphError> {
        let manager = SqliteConnectionManager::memory().with_init(|conn| {
            conn.execute_batch("PRAGMA foreign_keys=ON;")?;
            Ok(())
        });
        let pool = Pool::builder()
            .max_size(1)
            .build(manager)
            .map_err(GraphError::Pool)?;

        let store = Self {
            pool,
            graph: Arc::new(RwLock::new(StableGraph::new())),
            node_indices: Arc::new(RwLock::new(HashMap::new())),
            node_cache: Arc::new(RwLock::new(HashMap::new())),
            agent_nodes_cache: Arc::new(RwLock::new(None)),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<(), GraphError> {
        let conn = self.pool.get()?;
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                data TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS edges (
                id TEXT PRIMARY KEY,
                edge_type TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE,
                FOREIGN KEY (target_id) REFERENCES nodes(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                node_id TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
            CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_created_at ON nodes(created_at);
            CREATE INDEX IF NOT EXISTS idx_edges_created_at ON edges(created_at);
            CREATE INDEX IF NOT EXISTS idx_nodes_session_id ON nodes(json_extract(metadata, '$.session_id'));
            CREATE INDEX IF NOT EXISTS idx_nodes_type_created ON nodes(node_type, created_at);
            ",
        )?;
        Ok(())
    }

    fn rebuild_graph(&self) -> Result<(), GraphError> {
        let conn = self.pool.get()?;
        let mut graph = self.graph.write().map_err(|_| GraphError::LockPoisoned)?;
        let mut indices = self
            .node_indices
            .write()
            .map_err(|_| GraphError::LockPoisoned)?;

        graph.clear();
        indices.clear();

        let mut stmt = conn.prepare("SELECT id FROM nodes")?;
        let node_ids: Vec<NodeId> = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                Ok(NodeId(id))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        for node_id in node_ids {
            let idx = graph.add_node(node_id.clone());
            indices.insert(node_id, idx);
        }

        let mut stmt = conn.prepare("SELECT id, source_id, target_id FROM edges")?;
        let edges: Vec<(EdgeId, NodeId, NodeId)> = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let source: String = row.get(1)?;
                let target: String = row.get(2)?;
                Ok((EdgeId(id), NodeId(source), NodeId(target)))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        for (edge_id, source, target) in edges {
            if let (Some(&src_idx), Some(&tgt_idx)) = (indices.get(&source), indices.get(&target)) {
                graph.add_edge(src_idx, tgt_idx, edge_id);
            }
        }

        Ok(())
    }

    pub fn add_node(&self, node: GraphNode) -> Result<NodeId, GraphError> {
        let conn = self.pool.get()?;
        let data = serde_json::to_string(&node.node_type)?;
        let metadata = serde_json::to_string(&node.metadata)?;

        conn.execute(
            "INSERT INTO nodes (id, node_type, data, metadata, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                node.id.0,
                node.node_type.type_name(),
                data,
                metadata,
                node.created_at.to_rfc3339(),
                node.updated_at.to_rfc3339(),
            ],
        )?;

        // Invalidate agent cache if this is an agent node
        if node.node_type.type_name() == "agent"
            && let Ok(mut cache) = self.agent_nodes_cache.write()
        {
            *cache = None;
        }

        let mut graph = self.graph.write().map_err(|_| GraphError::LockPoisoned)?;
        let mut indices = self
            .node_indices
            .write()
            .map_err(|_| GraphError::LockPoisoned)?;
        let idx = graph.add_node(node.id.clone());
        indices.insert(node.id.clone(), idx);

        Ok(node.id)
    }

    pub fn get_node(&self, id: &NodeId) -> Result<GraphNode, GraphError> {
        // Check cache first
        {
            let cache = self
                .node_cache
                .read()
                .map_err(|_| GraphError::LockPoisoned)?;
            if let Some((node, instant)) = cache.get(id)
                && instant.elapsed() < NODE_CACHE_TTL
            {
                return Ok(node.clone());
            }
        }

        // Cache miss, query SQLite
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at FROM nodes WHERE id = ?1",
        )?;

        let row = stmt
            .query_row(params![id.0], |row| {
                let id: String = row.get(0)?;
                let data: String = row.get(1)?;
                let metadata: String = row.get(2)?;
                let created_at: String = row.get(3)?;
                let updated_at: String = row.get(4)?;
                Ok((id, data, metadata, created_at, updated_at))
            })
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => GraphError::NodeNotFound(id.0.clone()),
                other => GraphError::Sqlite(other),
            })?;

        let (id_str, data, metadata, created_at, updated_at) = row;
        let node_type: NodeType = serde_json::from_str(&data)?;
        let metadata: serde_json::Value = serde_json::from_str(&metadata)?;
        let created_at = chrono::DateTime::parse_from_rfc3339(&created_at)
            .map_err(|e| GraphError::NodeNotFound(format!("bad timestamp: {e}")))?
            .with_timezone(&chrono::Utc);
        let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at)
            .map_err(|e| GraphError::NodeNotFound(format!("bad timestamp: {e}")))?
            .with_timezone(&chrono::Utc);

        let node = GraphNode {
            id: NodeId(id_str),
            node_type,
            metadata,
            created_at,
            updated_at,
        };

        // Update cache
        {
            let mut cache = self
                .node_cache
                .write()
                .map_err(|_| GraphError::LockPoisoned)?;
            cache.insert(id.clone(), (node.clone(), Instant::now()));
        }

        Ok(node)
    }

    /// Return all Agent nodes from the graph, ordered by creation time (newest first).
    ///
    /// Used during server startup to restore sessions from the persistent graph.
    pub fn get_agent_nodes(&self) -> Result<Vec<(GraphNode, crate::nodes::AgentData)>, GraphError> {
        // Check cache first
        {
            let cache = self
                .agent_nodes_cache
                .read()
                .map_err(|_| GraphError::LockPoisoned)?;
            if let Some((cached, ts)) = &*cache
                && ts.elapsed() < AGENT_NODES_CACHE_TTL
            {
                return Ok(cached.clone());
            }
        }

        // Cache miss, query SQLite
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at
             FROM nodes
             WHERE node_type = 'agent'
             ORDER BY created_at DESC",
        )?;

        let rows: Vec<_> = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let data: String = row.get(1)?;
                let metadata: String = row.get(2)?;
                let created_at: String = row.get(3)?;
                let updated_at: String = row.get(4)?;
                Ok((id, data, metadata, created_at, updated_at))
            })?
            .collect::<Result<_, _>>()?;

        let mut result = Vec::new();
        for (id, data, metadata, created_at_str, updated_at_str) in rows {
            let node_type: NodeType = serde_json::from_str(&data)?;

            let agent_data = match &node_type {
                NodeType::Agent(d) => d.clone(),
                _ => continue,
            };

            let metadata: serde_json::Value = serde_json::from_str(&metadata)
                .unwrap_or(serde_json::Value::Object(Default::default()));

            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());

            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());

            let node = GraphNode {
                id: NodeId(id),
                node_type,
                metadata,
                created_at,
                updated_at,
            };

            result.push((node, agent_data));
        }

        // Update cache
        {
            let mut cache = self
                .agent_nodes_cache
                .write()
                .map_err(|_| GraphError::LockPoisoned)?;
            *cache = Some((result.clone(), Instant::now()));
        }

        Ok(result)
    }

    pub fn update_node(&self, id: &NodeId, mut node: GraphNode) -> Result<(), GraphError> {
        node.updated_at = chrono::Utc::now();
        if node.label().is_some() {
            let current = node
                .metadata
                .get("label_ver")
                .and_then(|value| value.as_u64())
                .unwrap_or(1);
            let next = current + 1;
            node.metadata["label_ver"] = serde_json::json!(next);
            if let Some(label) = node.label().map(str::to_string)
                && let Some((prefix, _)) = label.rsplit_once('_')
            {
                node.metadata["label"] = serde_json::json!(format!("{prefix}_{next}"));
            }
        }
        let conn = self.pool.get()?;
        let data = serde_json::to_string(&node.node_type)?;
        let metadata = serde_json::to_string(&node.metadata)?;

        let rows = conn.execute(
            "UPDATE nodes SET node_type = ?1, data = ?2, metadata = ?3, updated_at = ?4
             WHERE id = ?5",
            params![
                node.node_type.type_name(),
                data,
                metadata,
                node.updated_at.to_rfc3339(),
                id.0,
            ],
        )?;

        if rows == 0 {
            return Err(GraphError::NodeNotFound(id.0.clone()));
        }

        // Invalidate cache entry
        let mut cache = self
            .node_cache
            .write()
            .map_err(|_| GraphError::LockPoisoned)?;
        cache.remove(id);

        // Invalidate agent cache if this is an agent node
        if node.node_type.type_name() == "agent"
            && let Ok(mut cache) = self.agent_nodes_cache.write()
        {
            *cache = None;
        }

        Ok(())
    }

    /// Update summary, dismissed, and/or pinned flag on a Knowledge node. Other fields stay immutable.
    pub fn patch_knowledge(
        &self,
        node_id: &NodeId,
        dismissed: Option<bool>,
        summary: Option<String>,
        pinned: Option<bool>,
    ) -> Result<(), GraphError> {
        if dismissed.is_none() && summary.is_none() && pinned.is_none() {
            return Ok(());
        }
        let mut node = self.get_node(node_id)?;
        let NodeType::Knowledge(ref mut kd) = node.node_type else {
            return Err(GraphError::NotKnowledgeNode(node_id.0.clone()));
        };
        if let Some(s) = summary {
            kd.summary = s;
        }
        if let Some(d) = dismissed {
            if d {
                node.metadata["dismissed"] = serde_json::json!(true);
            } else if let serde_json::Value::Object(ref mut m) = node.metadata {
                m.remove("dismissed");
            }
        }
        if let Some(p) = pinned {
            if p {
                node.metadata["pinned"] = serde_json::json!(true);
            } else if let serde_json::Value::Object(ref mut m) = node.metadata {
                m.remove("pinned");
            }
        }
        self.update_node(node_id, node)
    }

    /// Set `TaskData.status` on a Task node.
    pub fn patch_task_status(
        &self,
        node_id: &NodeId,
        status: crate::nodes::TaskStatus,
    ) -> Result<(), GraphError> {
        let mut node = self.get_node(node_id)?;
        let NodeType::Task(ref mut td) = node.node_type else {
            return Err(GraphError::NotTaskNode(node_id.0.clone()));
        };
        td.status = status;
        self.update_node(node_id, node)
    }

    /// Mark a user Interaction node as edited (audit trail); does not change visible `content`.
    pub fn mark_interaction_edited(
        &self,
        node_id: &NodeId,
        original_content: &str,
    ) -> Result<(), GraphError> {
        let mut node = self.get_node(node_id)?;
        let NodeType::Interaction(_) = node.node_type else {
            return Err(GraphError::NotInteractionNode(node_id.0.clone()));
        };
        node.metadata["edited"] = serde_json::json!(true);
        node.metadata["original_content"] = serde_json::json!(original_content);
        self.update_node(node_id, node)
    }

    pub fn count_session_nodes(
        &self,
        session_id: &NodeId,
        node_type: &str,
    ) -> Result<u32, GraphError> {
        let conn = self.pool.get()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM nodes
             WHERE node_type = ?1
               AND json_extract(metadata, '$.session_id') = ?2",
            params![node_type, session_id.0],
            |row| row.get(0),
        )?;
        Ok(count as u32)
    }

    pub fn delete_node(&self, id: &NodeId) -> Result<(), GraphError> {
        let conn = self.pool.get()?;

        let node_type: String = conn.query_row(
            "SELECT node_type FROM nodes WHERE id = ?1",
            params![id.0],
            |row| row.get(0),
        )?;

        conn.execute(
            "DELETE FROM edges WHERE source_id = ?1 OR target_id = ?1",
            params![id.0],
        )?;

        let rows = conn.execute("DELETE FROM nodes WHERE id = ?1", params![id.0])?;
        if rows == 0 {
            return Err(GraphError::NodeNotFound(id.0.clone()));
        }

        let mut graph = self.graph.write().map_err(|_| GraphError::LockPoisoned)?;
        let mut indices = self
            .node_indices
            .write()
            .map_err(|_| GraphError::LockPoisoned)?;

        if let Some(idx) = indices.remove(id) {
            graph.remove_node(idx);
        }

        if let Ok(mut cache) = self.node_cache.write() {
            cache.remove(id);
        }
        if node_type == "agent"
            && let Ok(mut ac) = self.agent_nodes_cache.write()
        {
            *ac = None;
        }

        Ok(())
    }

    /// Delete every node belonging to a session: the agent node (`id == session_id`) and any node
    /// with `metadata.session_id == session_id`. Removes attached edges and embeddings via
    /// [`delete_node`]. Order is newest-first to shed leaves before older structural nodes.
    pub fn delete_session_subgraph(&self, session_id: &str) -> Result<usize, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id FROM nodes
             WHERE id = ?1 OR json_extract(metadata, '$.session_id') = ?1
             ORDER BY created_at DESC",
        )?;
        // Both clauses use ?1 — single bind (SQLite repeats the first parameter).
        let ids: Vec<String> = stmt
            .query_map(params![session_id], |row| row.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        drop(conn);

        let mut deleted = 0usize;
        for id_str in ids {
            let id = NodeId::from(id_str.as_str());
            if self.delete_node(&id).is_ok() {
                deleted += 1;
            }
        }
        Ok(deleted)
    }

    pub fn add_edge(&self, edge: GraphEdge) -> Result<EdgeId, GraphError> {
        let conn = self.pool.get()?;
        let metadata = serde_json::to_string(&edge.metadata)?;

        conn.execute(
            "INSERT INTO edges (id, edge_type, source_id, target_id, weight, metadata, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                edge.id.0,
                edge.edge_type.as_str(),
                edge.source.0,
                edge.target.0,
                edge.weight,
                metadata,
                edge.created_at.to_rfc3339(),
            ],
        )?;

        let mut graph = self.graph.write().map_err(|_| GraphError::LockPoisoned)?;
        let indices = self
            .node_indices
            .read()
            .map_err(|_| GraphError::LockPoisoned)?;

        let src_idx = *indices
            .get(&edge.source)
            .ok_or_else(|| GraphError::NodeNotFound(edge.source.0.clone()))?;
        let tgt_idx = *indices
            .get(&edge.target)
            .ok_or_else(|| GraphError::NodeNotFound(edge.target.0.clone()))?;

        graph.add_edge(src_idx, tgt_idx, edge.id.clone());

        Ok(edge.id)
    }

    /// Import nodes and edges from another graphirm SQLite database.
    ///
    /// Opens `path` read-only, reads every row of its `nodes` and `edges` tables
    /// (same schema as this store), and inserts them with `INSERT OR IGNORE` in a
    /// single transaction. A row whose id already exists in this store is skipped.
    /// An edge whose source or target node id is absent from both databases is also
    /// skipped. After committing, the newly inserted nodes and edges are added to
    /// the in-memory petgraph index and `agent_nodes_cache` is cleared.
    pub fn import_from(&self, path: &std::path::Path) -> Result<ImportCounts, GraphError> {
        use std::collections::HashSet;

        let bad = |e: rusqlite::Error| GraphError::InvalidImport(e.to_string());
        let source =
            rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .map_err(bad)?;

        type NodeRow = (String, String, String, String, String, String);
        type EdgeRow = (String, String, String, String, f64, String, String);

        // Read all nodes from the source database
        let source_nodes: Vec<NodeRow> = source
            .prepare("SELECT id, node_type, data, metadata, created_at, updated_at FROM nodes")
            .map_err(bad)?
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            })
            .map_err(bad)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(bad)?;

        // Read all edges from the source database
        let source_edges: Vec<EdgeRow> = source
            .prepare(
                "SELECT id, edge_type, source_id, target_id, weight, metadata, created_at FROM edges",
            )
            .map_err(bad)?
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                ))
            })
            .map_err(bad)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(bad)?;
        drop(source);

        let mut counts = ImportCounts::default();

        let mut conn = self.pool.get()?;
        // A real transaction: dropped without commit (any `?` below) it rolls back, so the
        // pooled connection never goes back with a transaction left open.
        let tx = conn.transaction()?;

        // Node ids already in this store, for the edge endpoint check.
        let mut known_node_ids: HashSet<String> = {
            let mut stmt = tx.prepare("SELECT id FROM nodes")?;
            stmt.query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<HashSet<_>, _>>()?
        };

        // Track newly inserted rows for the in-memory index update after commit
        let mut inserted_node_ids: Vec<String> = Vec::new();
        let mut inserted_edges: Vec<(String, String, String)> = Vec::new();

        // ── Insert nodes ────────────────────────────────────────────────────
        for (id, node_type, data, metadata, created_at, updated_at) in &source_nodes {
            let rows = tx.execute(
                "INSERT OR IGNORE INTO nodes (id, node_type, data, metadata, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, node_type, data, metadata, created_at, updated_at],
            )?;
            if rows == 0 {
                counts.nodes_skipped += 1;
            } else {
                inserted_node_ids.push(id.clone());
                counts.nodes_added += 1;
            }
            known_node_ids.insert(id.clone());
        }

        // ── Insert edges ────────────────────────────────────────────────────
        for (id, edge_type, source_id, target_id, weight, metadata, created_at) in &source_edges {
            if !known_node_ids.contains(source_id) || !known_node_ids.contains(target_id) {
                // source or target is absent from both databases
                counts.edges_skipped += 1;
                continue;
            }
            let rows = tx.execute(
                "INSERT OR IGNORE INTO edges \
                 (id, edge_type, source_id, target_id, weight, metadata, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    id, edge_type, source_id, target_id, weight, metadata, created_at
                ],
            )?;
            if rows == 0 {
                counts.edges_skipped += 1;
            } else {
                inserted_edges.push((id.clone(), source_id.clone(), target_id.clone()));
                counts.edges_added += 1;
            }
        }

        tx.commit()?;
        drop(conn);

        // ── Update in-memory petgraph index ─────────────────────────────────
        {
            let mut graph = self.graph.write().map_err(|_| GraphError::LockPoisoned)?;
            let mut indices = self
                .node_indices
                .write()
                .map_err(|_| GraphError::LockPoisoned)?;

            for node_id_str in &inserted_node_ids {
                let nid = NodeId(node_id_str.clone());
                let idx = graph.add_node(nid.clone());
                indices.insert(nid, idx);
            }

            for (edge_id, src, tgt) in &inserted_edges {
                if let (Some(&src_idx), Some(&tgt_idx)) = (
                    indices.get(&NodeId(src.clone())),
                    indices.get(&NodeId(tgt.clone())),
                ) {
                    graph.add_edge(src_idx, tgt_idx, EdgeId(edge_id.clone()));
                }
            }
        }

        // Clear agent_nodes_cache so it is rebuilt on next access
        if let Ok(mut cache) = self.agent_nodes_cache.write() {
            *cache = None;
        }

        Ok(counts)
    }

    /// Return all Interaction nodes for a session, ordered by creation time (oldest first).
    ///
    /// Session is identified by the agent node id stored in each node's `metadata.session_id`.
    /// Used for corpus export (assistant turns) and session thread export.
    pub fn get_session_interactions(&self, session_id: &str) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at
             FROM nodes
             WHERE node_type = 'interaction'
               AND json_extract(metadata, '$.session_id') = ?1
             ORDER BY created_at ASC",
        )?;

        let rows: Vec<_> = stmt
            .query_map(params![session_id], |row| {
                let id: String = row.get(0)?;
                let data: String = row.get(1)?;
                let metadata: String = row.get(2)?;
                let created_at: String = row.get(3)?;
                let updated_at: String = row.get(4)?;
                Ok((id, data, metadata, created_at, updated_at))
            })?
            .collect::<Result<_, _>>()?;

        let mut result = Vec::new();
        for (id, data, metadata, created_at_str, updated_at_str) in rows {
            let node_type: NodeType = serde_json::from_str(&data)?;
            let metadata: serde_json::Value = serde_json::from_str(&metadata)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());

            result.push(GraphNode {
                id: NodeId(id),
                node_type,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(result)
    }

    pub fn get_edge(&self, id: &EdgeId) -> Result<GraphEdge, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, edge_type, source_id, target_id, weight, metadata, created_at
             FROM edges WHERE id = ?1",
        )?;

        let row = stmt
            .query_row(params![id.0], |row| {
                let id: String = row.get(0)?;
                let edge_type: String = row.get(1)?;
                let source: String = row.get(2)?;
                let target: String = row.get(3)?;
                let weight: f64 = row.get(4)?;
                let metadata: String = row.get(5)?;
                let created_at: String = row.get(6)?;
                Ok((id, edge_type, source, target, weight, metadata, created_at))
            })
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => GraphError::EdgeNotFound(id.0.clone()),
                other => GraphError::Sqlite(other),
            })?;

        let (id_str, edge_type_str, source, target, weight, metadata, created_at) = row;

        let edge_type: EdgeType = serde_json::from_str(&format!("\"{edge_type_str}\""))?;
        let metadata: serde_json::Value = serde_json::from_str(&metadata)?;
        let created_at = chrono::DateTime::parse_from_rfc3339(&created_at)
            .map_err(|e| GraphError::EdgeNotFound(format!("bad timestamp: {e}")))?
            .with_timezone(&chrono::Utc);

        Ok(GraphEdge {
            id: EdgeId(id_str),
            edge_type,
            source: NodeId(source),
            target: NodeId(target),
            weight,
            metadata,
            created_at,
        })
    }

    /// Return all edges (with full metadata) that touch `id` in either direction.
    ///
    /// Use this instead of calling `neighbors` once per edge type when you need
    /// to aggregate over all edge types — it issues a single DB query instead of
    /// one per edge type × direction.
    pub fn edges_for_node(&self, id: &NodeId) -> Result<Vec<GraphEdge>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, edge_type, source_id, target_id, weight, metadata, created_at
             FROM edges
             WHERE source_id = ?1 OR target_id = ?1",
        )?;

        let edges = stmt
            .query_map(params![id.0], |row| {
                let id: String = row.get(0)?;
                let edge_type: String = row.get(1)?;
                let source: String = row.get(2)?;
                let target: String = row.get(3)?;
                let weight: f64 = row.get(4)?;
                let metadata: String = row.get(5)?;
                let created_at: String = row.get(6)?;
                Ok((id, edge_type, source, target, weight, metadata, created_at))
            })?
            .filter_map(|r| r.ok())
            .filter_map(|(id_str, et_str, src, tgt, w, meta, ts)| {
                let edge_type: EdgeType = serde_json::from_str(&format!("\"{et_str}\"")).ok()?;
                let metadata: serde_json::Value = serde_json::from_str(&meta).ok()?;
                let created_at = chrono::DateTime::parse_from_rfc3339(&ts)
                    .ok()?
                    .with_timezone(&chrono::Utc);
                Some(GraphEdge {
                    id: EdgeId(id_str),
                    edge_type,
                    source: NodeId(src),
                    target: NodeId(tgt),
                    weight: w,
                    metadata,
                    created_at,
                })
            })
            .collect();

        Ok(edges)
    }

    pub fn neighbors(
        &self,
        id: &NodeId,
        edge_type: Option<EdgeType>,
        direction: Direction,
    ) -> Result<Vec<GraphNode>, GraphError> {
        let neighbor_ids = {
            let conn = self.pool.get()?;

            let (query, has_edge_filter) = match (&direction, &edge_type) {
                (Direction::Outgoing, Some(_)) => (
                    "SELECT target_id FROM edges WHERE source_id = ?1 AND edge_type = ?2",
                    true,
                ),
                (Direction::Outgoing, None) => {
                    ("SELECT target_id FROM edges WHERE source_id = ?1", false)
                }
                (Direction::Incoming, Some(_)) => (
                    "SELECT source_id FROM edges WHERE target_id = ?1 AND edge_type = ?2",
                    true,
                ),
                (Direction::Incoming, None) => {
                    ("SELECT source_id FROM edges WHERE target_id = ?1", false)
                }
            };

            let mut stmt = conn.prepare(query)?;
            if has_edge_filter {
                let et_str = edge_type.unwrap().as_str();
                stmt.query_map(params![id.0, et_str], |row| {
                    let nid: String = row.get(0)?;
                    Ok(NodeId(nid))
                })?
                .collect::<Result<Vec<_>, _>>()?
            } else {
                stmt.query_map(params![id.0], |row| {
                    let nid: String = row.get(0)?;
                    Ok(NodeId(nid))
                })?
                .collect::<Result<Vec<_>, _>>()?
            }
        };

        let mut neighbors = Vec::new();
        for nid in neighbor_ids {
            neighbors.push(self.get_node(&nid)?);
        }

        Ok(neighbors)
    }

    pub fn traverse(
        &self,
        start: &NodeId,
        edge_types: &[EdgeType],
        max_depth: usize,
    ) -> Result<Vec<(GraphNode, usize)>, GraphError> {
        use std::collections::{HashSet, VecDeque};

        let mut visited = HashSet::new();
        visited.insert(start.clone());
        let mut queue = VecDeque::new();
        queue.push_back((start.clone(), 0_usize));
        let mut result = Vec::new();

        let edge_type_strs: Vec<&str> = edge_types.iter().map(|et| et.as_str()).collect();

        while let Some((current_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            let neighbor_ids = {
                let conn = self.pool.get()?;
                let placeholders: String = edge_type_strs
                    .iter()
                    .map(|_| "?")
                    .collect::<Vec<_>>()
                    .join(", ");
                let query = format!(
                    "SELECT target_id FROM edges WHERE source_id = ?1 AND edge_type IN ({placeholders})"
                );

                let mut stmt = conn.prepare(&query)?;

                use rusqlite::types::ToSql;
                let mut params_vec: Vec<Box<dyn ToSql>> = Vec::new();
                params_vec.push(Box::new(current_id.0.clone()));
                for et in &edge_type_strs {
                    params_vec.push(Box::new(et.to_string()));
                }
                let params_refs: Vec<&dyn ToSql> = params_vec.iter().map(|p| p.as_ref()).collect();

                stmt.query_map(params_refs.as_slice(), |row| {
                    let nid: String = row.get(0)?;
                    Ok(NodeId(nid))
                })?
                .collect::<Result<Vec<_>, _>>()?
            };

            for nid in neighbor_ids {
                if visited.insert(nid.clone()) {
                    let node = self.get_node(&nid)?;
                    result.push((node, depth + 1));
                    queue.push_back((nid, depth + 1));
                }
            }
        }

        Ok(result)
    }

    /// Walk `RespondsTo` edges backwards from `leaf_id` to the root of the conversation.
    /// Returns nodes newest-first: [leaf, ..., root].
    pub fn conversation_thread(&self, leaf_id: &NodeId) -> Result<Vec<GraphNode>, GraphError> {
        let mut thread = Vec::new();
        let mut current_id = leaf_id.clone();

        loop {
            let node = self.get_node(&current_id)?;
            thread.push(node);

            let parent_id: Option<String> = {
                let conn = self.pool.get()?;
                conn.query_row(
                    "SELECT target_id FROM edges WHERE source_id = ?1 AND edge_type = 'responds_to' LIMIT 1",
                    params![current_id.0],
                    |row| row.get(0),
                )
                .ok()
            };

            match parent_id {
                Some(pid) => current_id = NodeId(pid),
                None => break,
            }
        }

        Ok(thread)
    }

    /// Return all `Interaction` nodes for a session, ordered chronologically (oldest first).
    ///
    /// Filters on `metadata.session_id` (JSON string). Returns an empty vector when no
    /// interactions exist for that session.
    pub fn get_session_chain(&self, session_id: &str) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at
             FROM nodes
             WHERE node_type = 'interaction'
               AND json_extract(metadata, '$.session_id') = ?1
             ORDER BY created_at ASC, id ASC",
        )?;

        let rows = stmt
            .query_map(params![session_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut nodes = Vec::with_capacity(rows.len());
        for (id_str, data, meta_str, created_at_str, updated_at_str) in rows {
            let node_type_val: NodeType = serde_json::from_str(&data)?;
            let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map_err(|e| GraphError::NodeNotFound(format!("bad timestamp: {e}")))?
                .with_timezone(&chrono::Utc);
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map_err(|e| GraphError::NodeNotFound(format!("bad timestamp: {e}")))?
                .with_timezone(&chrono::Utc);
            nodes.push(GraphNode {
                id: NodeId(id_str),
                node_type: node_type_val,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(nodes)
    }

    /// Extract a subgraph rooted at `root` up to `depth` hops (following all outgoing edges).
    /// Returns the root node plus all reachable nodes, and all edges between them.
    pub fn subgraph(
        &self,
        root: &NodeId,
        depth: usize,
    ) -> Result<(Vec<GraphNode>, Vec<GraphEdge>), GraphError> {
        use std::collections::{HashSet, VecDeque};

        let mut visited = HashSet::new();
        visited.insert(root.clone());
        let mut queue = VecDeque::new();
        queue.push_back((root.clone(), 0_usize));
        let mut nodes = vec![self.get_node(root)?];

        while let Some((current_id, d)) = queue.pop_front() {
            if d >= depth {
                continue;
            }

            let neighbor_ids = {
                let conn = self.pool.get()?;
                let mut stmt = conn.prepare("SELECT target_id FROM edges WHERE source_id = ?1")?;
                stmt.query_map(params![current_id.0], |row| {
                    let nid: String = row.get(0)?;
                    Ok(NodeId(nid))
                })?
                .collect::<Result<Vec<_>, _>>()?
            };

            for nid in neighbor_ids {
                if visited.insert(nid.clone()) {
                    nodes.push(self.get_node(&nid)?);
                    queue.push_back((nid, d + 1));
                }
            }
        }

        let mut edges = Vec::new();
        for node_id in &visited {
            let edge_ids = {
                let conn = self.pool.get()?;
                let mut stmt = conn.prepare("SELECT id FROM edges WHERE source_id = ?1")?;
                stmt.query_map(params![node_id.0], |row| {
                    let eid: String = row.get(0)?;
                    Ok(EdgeId(eid))
                })?
                .collect::<Result<Vec<_>, _>>()?
            };

            for eid in edge_ids {
                let edge = self.get_edge(&eid)?;
                if visited.contains(&edge.target) {
                    edges.push(edge);
                }
            }
        }

        Ok((nodes, edges))
    }

    /// Return total node count.
    pub fn node_count_db(&self) -> Result<u64, GraphError> {
        let conn = self.pool.get()?;
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM nodes", [], |r| r.get(0))?;
        Ok(count as u64)
    }

    /// Return total edge count.
    pub fn edge_count_db(&self) -> Result<u64, GraphError> {
        let conn = self.pool.get()?;
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM edges", [], |r| r.get(0))?;
        Ok(count as u64)
    }

    /// Return node counts grouped by type.
    pub fn node_counts_by_type(&self) -> Result<Vec<(String, u64)>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT node_type, COUNT(*) FROM nodes GROUP BY node_type ORDER BY COUNT(*) DESC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let t: String = row.get(0)?;
                let c: i64 = row.get(1)?;
                Ok((t, c as u64))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Return the `limit` most recently created nodes, newest first.
    pub fn list_recent_nodes(&self, limit: usize) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at \
             FROM nodes ORDER BY created_at DESC LIMIT ?1",
        )?;

        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map([limit as i64], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut nodes = Vec::with_capacity(rows.len());
        for (id_str, data, metadata, created_at_str, updated_at_str) in rows {
            let node_type: NodeType = serde_json::from_str(&data)?;
            let metadata: serde_json::Value = serde_json::from_str(&metadata)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            nodes.push(GraphNode {
                id: NodeId(id_str),
                node_type,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(nodes)
    }

    /// Enumerate nodes of a given type, with optional session and metadata filters.
    ///
    /// - `node_type`: one of `"interaction"`, `"agent"`, `"content"`, `"task"`, `"knowledge"`
    /// - `session_id`: when `Some`, only nodes whose `metadata["session_id"]` equals this value
    /// - `metadata_filter`: when `Some`, performs exact-match on each top-level key/value pair in
    ///   the serialized node metadata (e.g. `{"status": "failed"}` matches a Task with
    ///   `TaskStatus::Failed` which serializes as `"failed"`)
    /// - `limit`: maximum number of results to return
    pub fn list_nodes_by_type(
        &self,
        node_type: &str,
        session_id: Option<&str>,
        metadata_filter: Option<&serde_json::Value>,
        limit: usize,
    ) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;

        // Fast path: no filters - push limit into SQL
        if session_id.is_none() && metadata_filter.is_none() {
            let mut stmt = conn.prepare(
                "SELECT id, data, metadata, created_at, updated_at \
                 FROM nodes WHERE node_type = ?1 ORDER BY created_at DESC LIMIT ?2",
            )?;

            let rows: Vec<(String, String, String, String, String)> = stmt
                .query_map(params![node_type, limit as i64], |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                })?
                .collect::<Result<Vec<_>, _>>()?;

            let mut results = Vec::with_capacity(rows.len());
            for (id_str, data, meta_str, created_at_str, updated_at_str) in rows {
                let node_type_val: NodeType = serde_json::from_str(&data)?;
                let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                    .unwrap_or(serde_json::Value::Object(Default::default()));
                let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .unwrap_or_else(|_| chrono::Utc::now());
                let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                    .map(|dt| dt.with_timezone(&chrono::Utc))
                    .unwrap_or_else(|_| chrono::Utc::now());
                results.push(GraphNode {
                    id: NodeId(id_str),
                    node_type: node_type_val,
                    metadata,
                    created_at,
                    updated_at,
                });
            }
            return Ok(results);
        }

        // Filtered path: fetch with safety cap, apply Rust-side filtering
        let safety_cap = limit * 10;
        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at \
             FROM nodes WHERE node_type = ?1 ORDER BY created_at DESC LIMIT ?2",
        )?;

        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map(params![node_type, safety_cap as i64], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut results = Vec::new();
        for (id_str, data, meta_str, created_at_str, updated_at_str) in rows {
            if results.len() >= limit {
                break;
            }
            let node_type_val: NodeType = serde_json::from_str(&data)?;
            let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                .unwrap_or(serde_json::Value::Object(Default::default()));

            // session_id filter
            if let Some(sid) = session_id {
                match metadata.get("session_id").and_then(|v| v.as_str()) {
                    Some(v) if v == sid => {}
                    _ => continue,
                }
            }

            // metadata exact-match filter
            if let Some(filter) = metadata_filter
                && let Some(filter_obj) = filter.as_object()
            {
                let node_meta_str = serde_json::to_string(&node_type_val)?;
                let node_meta_val: serde_json::Value =
                    serde_json::from_str(&node_meta_str).unwrap_or_default();
                let mut all_match = true;
                for (key, expected) in filter_obj {
                    let actual = node_meta_val.get(key).or_else(|| metadata.get(key));
                    if actual != Some(expected) {
                        all_match = false;
                        break;
                    }
                }
                if !all_match {
                    continue;
                }
            }

            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            results.push(GraphNode {
                id: NodeId(id_str),
                node_type: node_type_val,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(results)
    }

    /// Keyword search over reply pieces: `Content` nodes of type `reply_part` and `reply_line`.
    ///
    /// Case-insensitive substring match of `query` against the node body (a part's body is its
    /// heading, a line's body is its text), newest first by `created_at`, at most `limit` hits.
    ///
    /// Only parts carry a `kind` (in `metadata["kind"]`). A line's kind is the kind of its parent
    /// part (the part that `Contains` it). `kind`, when `Some`, keeps only hits whose (own or
    /// parent) kind equals it. `reply_id` is the reply the piece belongs to: the parent of a part,
    /// or the grandparent of a line, found through `Contains` edges.
    pub fn search_reply_pieces(
        &self,
        query: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ReplyPieceHit>, GraphError> {
        let conn = self.pool.get()?;
        let query_lower = query.to_lowercase();

        // The one Contains parent of a node: (id, metadata). None for a root or orphan.
        let parent_of = |id: &str| -> Result<Option<(String, serde_json::Value)>, GraphError> {
            let mut stmt = conn.prepare_cached(
                "SELECT p.id, p.metadata FROM edges e JOIN nodes p ON p.id = e.source_id \
                 WHERE e.target_id = ?1 AND e.edge_type = ?2 LIMIT 1",
            )?;
            let mut rows = stmt.query(params![id, EdgeType::Contains.as_str()])?;
            match rows.next()? {
                Some(row) => {
                    let pid: String = row.get(0)?;
                    let meta: String = row.get(1)?;
                    let meta = serde_json::from_str(&meta)
                        .unwrap_or(serde_json::Value::Object(Default::default()));
                    Ok(Some((pid, meta)))
                }
                None => Ok(None),
            }
        };
        let kind_of = |meta: &serde_json::Value| {
            meta.get("kind")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        };

        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at FROM nodes \
             WHERE node_type = 'content' \
               AND json_extract(data, '$.content_type') IN ('reply_part', 'reply_line') \
             ORDER BY created_at DESC",
        )?;
        let mut rows = stmt.query([])?;

        let mut results = Vec::new();
        while results.len() < limit {
            let Some(row) = rows.next()? else { break };
            let id_str: String = row.get(0)?;
            let data: String = row.get(1)?;
            let meta_str: String = row.get(2)?;
            let created_at_str: String = row.get(3)?;
            let updated_at_str: String = row.get(4)?;

            let node_type_val: NodeType = serde_json::from_str(&data)?;
            let NodeType::Content(ref cd) = node_type_val else {
                continue;
            };
            if !cd.body.to_lowercase().contains(&query_lower) {
                continue;
            }

            let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let parent = parent_of(&id_str)?;
            let (piece_kind, reply_id) = if cd.content_type == "reply_part" {
                (kind_of(&metadata), parent.map(|(pid, _)| pid))
            } else {
                match parent {
                    Some((part_id, part_meta)) => (
                        kind_of(&part_meta),
                        parent_of(&part_id)?.map(|(rid, _)| rid),
                    ),
                    None => (None, None),
                }
            };
            if let Some(k) = kind
                && piece_kind.as_deref() != Some(k)
            {
                continue;
            }

            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            results.push(ReplyPieceHit {
                node: GraphNode {
                    id: NodeId(id_str),
                    node_type: node_type_val,
                    metadata,
                    created_at,
                    updated_at,
                },
                kind: piece_kind,
                reply_id: reply_id.map(NodeId),
            });
        }
        Ok(results)
    }

    /// Keyword search over `Knowledge` nodes.
    ///
    /// Performs case-insensitive matching of `query` against the node's `entity`,
    /// `entity_type`, and `summary` fields. Optional filters narrow results further.
    ///
    /// - `query`: non-empty keyword to search for (lowercased before matching)
    /// - `entity_type`: when `Some`, only nodes whose `entity_type` equals this value
    /// - `session_id`: when `Some`, only nodes whose `metadata["session_id"]` equals this value
    /// - `limit`: maximum number of results to return, ordered by `created_at` descending
    pub fn search_knowledge(
        &self,
        query: &str,
        entity_type: Option<&str>,
        session_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;
        let query_lower = query.to_lowercase();

        let mut stmt = conn.prepare(
            "SELECT id, data, metadata, created_at, updated_at \
             FROM nodes WHERE node_type = 'knowledge' ORDER BY created_at DESC",
        )?;

        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut results = Vec::new();
        for (id_str, data, meta_str, created_at_str, updated_at_str) in rows {
            if results.len() >= limit {
                break;
            }
            let node_type_val: NodeType = serde_json::from_str(&data)?;
            let NodeType::Knowledge(ref kd) = node_type_val else {
                continue;
            };

            // entity_type filter
            if let Some(et) = entity_type
                && kd.entity_type != et
            {
                continue;
            }

            let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                .unwrap_or(serde_json::Value::Object(Default::default()));

            // session_id filter
            if let Some(sid) = session_id {
                match metadata.get("session_id").and_then(|v| v.as_str()) {
                    Some(v) if v == sid => {}
                    _ => continue,
                }
            }

            // keyword match (case-insensitive)
            let matches = kd.entity.to_lowercase().contains(&query_lower)
                || kd.entity_type.to_lowercase().contains(&query_lower)
                || kd.summary.to_lowercase().contains(&query_lower);
            if !matches {
                continue;
            }

            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            results.push(GraphNode {
                id: NodeId(id_str),
                node_type: node_type_val,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(results)
    }

    /// Return all pinned Knowledge nodes (metadata["pinned"] = true), ordered by creation time (oldest first).
    ///
    /// These are global rules/conventions that should always surface regardless of recency.
    pub fn list_pinned_knowledge(&self, limit: usize) -> Result<Vec<GraphNode>, GraphError> {
        self.pinned_knowledge(
            "SELECT id, data, metadata, created_at, updated_at \
             FROM nodes WHERE node_type = 'knowledge' AND json_extract(metadata, '$.pinned') = 1 \
             ORDER BY created_at ASC LIMIT ?1",
            [limit as i64],
        )
    }

    /// How many pinned Knowledge nodes there are.
    pub fn count_pinned_knowledge(&self) -> Result<usize, GraphError> {
        let conn = self.pool.get()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM nodes \
             WHERE node_type = 'knowledge' AND json_extract(metadata, '$.pinned') = 1",
            [],
            |row| row.get(0),
        )?;
        Ok(count as usize)
    }

    /// Pinned Knowledge nodes whose entity is exactly one of `names`, newest first. With
    /// `entity_type`, only nodes of that type.
    pub fn pinned_knowledge_about(
        &self,
        names: &[String],
        entity_type: Option<&str>,
        limit: usize,
    ) -> Result<Vec<GraphNode>, GraphError> {
        self.pinned_knowledge(
            "SELECT id, data, metadata, created_at, updated_at \
             FROM nodes WHERE node_type = 'knowledge' AND json_extract(metadata, '$.pinned') = 1 \
               AND json_extract(data, '$.entity') IN (SELECT value FROM json_each(?1)) \
               AND (?2 IS NULL OR json_extract(data, '$.entity_type') = ?2) \
             ORDER BY created_at DESC LIMIT ?3",
            rusqlite::params![serde_json::to_string(names)?, entity_type, limit as i64],
        )
    }

    /// Runs `sql`, which selects id, data, metadata, created_at and updated_at of Knowledge nodes.
    fn pinned_knowledge(
        &self,
        sql: &str,
        params: impl rusqlite::Params,
    ) -> Result<Vec<GraphNode>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare(sql)?;
        let rows: Vec<(String, String, String, String, String)> = stmt
            .query_map(params, |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut results = Vec::with_capacity(rows.len());
        for (id_str, data, meta_str, created_at_str, updated_at_str) in rows {
            let node_type_val: NodeType = serde_json::from_str(&data)?;
            let NodeType::Knowledge(ref _kd) = node_type_val else {
                continue;
            };
            let metadata: serde_json::Value = serde_json::from_str(&meta_str)
                .unwrap_or(serde_json::Value::Object(Default::default()));
            let created_at = chrono::DateTime::parse_from_rfc3339(&created_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            let updated_at = chrono::DateTime::parse_from_rfc3339(&updated_at_str)
                .map(|dt| dt.with_timezone(&chrono::Utc))
                .unwrap_or_else(|_| chrono::Utc::now());
            results.push(GraphNode {
                id: NodeId(id_str),
                node_type: node_type_val,
                metadata,
                created_at,
                updated_at,
            });
        }
        Ok(results)
    }

    /// Store an embedding vector for a node. Overwrites any existing embedding.
    // Bytes are stored in native-endian order via bytemuck::cast_slice.
    // This is correct for single-machine SQLite but will silently corrupt
    // embeddings if the .db file is moved between architectures.
    pub fn set_embedding(&self, node_id: &NodeId, embedding: &[f32]) -> Result<(), GraphError> {
        let conn = self.pool.get()?;
        let bytes: &[u8] = bytemuck::cast_slice(embedding);
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (node_id, embedding) VALUES (?1, ?2)",
            params![node_id.0, bytes],
        )?;
        Ok(())
    }

    /// Retrieve the embedding vector for a node, if one exists.
    pub fn get_embedding(&self, node_id: &NodeId) -> Result<Option<Vec<f32>>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare("SELECT embedding FROM embeddings WHERE node_id = ?1")?;
        let result = stmt.query_row(params![node_id.0], |row| {
            let bytes: Vec<u8> = row.get(0)?;
            Ok(bytes)
        });

        match result {
            Ok(bytes) => {
                let floats: &[f32] = bytemuck::cast_slice(&bytes);
                Ok(Some(floats.to_vec()))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Retrieve all stored embeddings as (NodeId, Vec<f32>) pairs.
    pub fn get_all_embeddings(&self) -> Result<Vec<(NodeId, Vec<f32>)>, GraphError> {
        let conn = self.pool.get()?;
        let mut stmt = conn.prepare("SELECT node_id, embedding FROM embeddings")?;
        let rows = stmt.query_map([], |row| {
            let id: String = row.get(0)?;
            let bytes: Vec<u8> = row.get(1)?;
            Ok((id, bytes))
        })?;

        let mut results = Vec::new();
        for row in rows {
            let (id, bytes) = row?;
            let floats: &[f32] = bytemuck::cast_slice(&bytes);
            results.push((NodeId(id), floats.to_vec()));
        }
        Ok(results)
    }

    /// Compute PageRank scores for all nodes in the graph.
    /// Returns a vector of (NodeId, score) pairs sorted by score descending.
    pub fn pagerank(&self) -> Result<Vec<(NodeId, f64)>, GraphError> {
        let graph = self.graph.read().map_err(|_| GraphError::LockPoisoned)?;
        let indices = self
            .node_indices
            .read()
            .map_err(|_| GraphError::LockPoisoned)?;

        if graph.node_count() == 0 {
            return Ok(Vec::new());
        }

        let damping = 0.85_f64;
        let iterations = 100;
        let n = graph.node_count() as f64;
        let initial = 1.0 / n;

        let node_indices_vec: Vec<petgraph::graph::NodeIndex> = graph.node_indices().collect();
        let mut scores: HashMap<petgraph::graph::NodeIndex, f64> =
            node_indices_vec.iter().map(|&idx| (idx, initial)).collect();

        for _ in 0..iterations {
            let mut new_scores: HashMap<petgraph::graph::NodeIndex, f64> = node_indices_vec
                .iter()
                .map(|&idx| (idx, (1.0 - damping) / n))
                .collect();

            for &idx in &node_indices_vec {
                let out_degree = graph
                    .neighbors_directed(idx, petgraph::Direction::Outgoing)
                    .count();
                if out_degree == 0 {
                    let share = scores[&idx] / n;
                    for &other in &node_indices_vec {
                        *new_scores.get_mut(&other).unwrap() += damping * share;
                    }
                } else {
                    let share = scores[&idx] / out_degree as f64;
                    for neighbor in graph.neighbors_directed(idx, petgraph::Direction::Outgoing) {
                        *new_scores.get_mut(&neighbor).unwrap() += damping * share;
                    }
                }
            }

            scores = new_scores;
        }

        let idx_to_id: HashMap<petgraph::graph::NodeIndex, NodeId> = indices
            .iter()
            .map(|(nid, &idx)| (idx, nid.clone()))
            .collect();

        let mut result: Vec<(NodeId, f64)> = scores
            .into_iter()
            .filter_map(|(idx, score)| idx_to_id.get(&idx).map(|nid| (nid.clone(), score)))
            .collect();

        result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_memory_creates_tables() {
        let store = GraphStore::open_memory().unwrap();
        let conn = store.pool.get().unwrap();

        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='nodes'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);

        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='edges'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    use crate::nodes::{InteractionData, KnowledgeData, NodeType};

    #[test]
    fn add_and_get_node_roundtrip() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hello!".to_string(),
            token_count: Some(3),
        }));
        let id = node.id.clone();

        let returned_id = store.add_node(node).unwrap();
        assert_eq!(returned_id, id);

        let fetched = store.get_node(&id).unwrap();
        assert_eq!(fetched.id, id);
        match &fetched.node_type {
            NodeType::Interaction(data) => {
                assert_eq!(data.role, "user");
                assert_eq!(data.content, "Hello!");
                assert_eq!(data.token_count, Some(3));
            }
            _ => panic!("expected Interaction"),
        }
    }

    #[test]
    fn get_nonexistent_node_returns_error() {
        let store = GraphStore::open_memory().unwrap();
        let result = store.get_node(&NodeId::from("nonexistent"));
        assert!(result.is_err());
        match result.unwrap_err() {
            GraphError::NodeNotFound(id) => assert_eq!(id, "nonexistent"),
            other => panic!("expected NodeNotFound, got: {other}"),
        }
    }

    #[test]
    fn add_node_updates_petgraph() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "test".to_string(),
            token_count: None,
        }));
        let id = node.id.clone();
        store.add_node(node).unwrap();

        let indices = store.node_indices.read().unwrap();
        assert!(indices.contains_key(&id));

        let graph = store.graph.read().unwrap();
        assert_eq!(graph.node_count(), 1);
    }

    #[test]
    fn update_node_changes_fields() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Task(crate::nodes::TaskData {
            title: "Original".to_string(),
            description: "First version".to_string(),
            status: crate::nodes::TaskStatus::Pending,
            priority: Some(1),
        }));
        let id = node.id.clone();
        store.add_node(node.clone()).unwrap();

        let mut updated = node;
        updated.node_type = NodeType::Task(crate::nodes::TaskData {
            title: "Updated".to_string(),
            description: "Second version".to_string(),
            status: crate::nodes::TaskStatus::Running,
            priority: Some(2),
        });
        store.update_node(&id, updated).unwrap();

        let fetched = store.get_node(&id).unwrap();
        match &fetched.node_type {
            NodeType::Task(data) => {
                assert_eq!(data.title, "Updated");
                assert_eq!(data.status, crate::nodes::TaskStatus::Running);
            }
            _ => panic!("expected Task"),
        }
        assert!(fetched.updated_at > fetched.created_at);
    }

    #[test]
    fn update_node_bumps_label_version_when_labeled() {
        let store = GraphStore::open_memory().unwrap();
        let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "first".to_string(),
            token_count: None,
        }));
        node.set_label("interaction_1_2_1");
        let id = node.id.clone();
        store.add_node(node.clone()).unwrap();

        let mut updated = node;
        updated.metadata["label_ver"] = serde_json::json!(4);
        if let NodeType::Interaction(data) = &mut updated.node_type {
            data.content = "second".to_string();
        }

        store.update_node(&id, updated).unwrap();

        let fetched = store.get_node(&id).unwrap();
        assert_eq!(fetched.label(), Some("interaction_1_2_5"));
        assert_eq!(
            fetched.metadata.get("label_ver"),
            Some(&serde_json::json!(5))
        );
    }

    #[test]
    fn patch_knowledge_updates_summary_and_dismissed() {
        let store = GraphStore::open_memory().unwrap();
        let kn = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "e".to_string(),
            entity_type: "note".to_string(),
            summary: "old".to_string(),
            confidence: 1.0,
        }));
        let id = kn.id.clone();
        store.add_node(kn).unwrap();
        store
            .patch_knowledge(&id, Some(true), Some("new".to_string()), None)
            .unwrap();
        let n = store.get_node(&id).unwrap();
        assert_eq!(n.metadata.get("dismissed"), Some(&serde_json::json!(true)));
        match &n.node_type {
            NodeType::Knowledge(k) => assert_eq!(k.summary, "new"),
            _ => panic!("expected Knowledge"),
        }
    }

    #[test]
    fn patch_knowledge_sets_and_clears_pinned() {
        let store = GraphStore::open_memory().unwrap();
        let kn = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "e".to_string(),
            entity_type: "note".to_string(),
            summary: "s".to_string(),
            confidence: 1.0,
        }));
        let id = kn.id.clone();
        store.add_node(kn).unwrap();
        store.patch_knowledge(&id, None, None, Some(true)).unwrap();
        let n = store.get_node(&id).unwrap();
        assert_eq!(n.metadata.get("pinned"), Some(&serde_json::json!(true)));
        store.patch_knowledge(&id, None, None, Some(false)).unwrap();
        let n2 = store.get_node(&id).unwrap();
        assert!(n2.metadata.get("pinned").is_none());
    }

    #[test]
    fn patch_task_status_updates_status() {
        let store = GraphStore::open_memory().unwrap();
        let task = GraphNode::new(NodeType::Task(crate::nodes::TaskData {
            title: "t".to_string(),
            description: "d".to_string(),
            status: crate::nodes::TaskStatus::Pending,
            priority: None,
        }));
        let id = task.id.clone();
        store.add_node(task).unwrap();
        store
            .patch_task_status(&id, crate::nodes::TaskStatus::Completed)
            .unwrap();
        let n = store.get_node(&id).unwrap();
        match n.node_type {
            NodeType::Task(ref d) => {
                assert_eq!(d.status, crate::nodes::TaskStatus::Completed);
            }
            _ => panic!("expected Task"),
        }
    }

    #[test]
    fn mark_interaction_edited_sets_metadata() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "hi".to_string(),
            token_count: None,
        }));
        let id = node.id.clone();
        store.add_node(node).unwrap();
        store.mark_interaction_edited(&id, "hi").unwrap();
        let n = store.get_node(&id).unwrap();
        assert_eq!(n.metadata.get("edited"), Some(&serde_json::json!(true)));
        assert_eq!(
            n.metadata.get("original_content"),
            Some(&serde_json::json!("hi"))
        );
    }

    #[test]
    fn count_session_nodes_filters_by_session_and_type() {
        let store = GraphStore::open_memory().unwrap();

        let mut session_content = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: Some("src/main.rs".to_string()),
            body: "fn main() {}".to_string(),
            language: Some("rust".to_string()),
        }));
        session_content.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(session_content).unwrap();

        let mut same_session_other_type = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "tool".to_string(),
            content: "tool result".to_string(),
            token_count: None,
        }));
        same_session_other_type.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(same_session_other_type).unwrap();

        let mut other_session_content =
            GraphNode::new(NodeType::Content(crate::nodes::ContentData {
                content_type: "file".to_string(),
                path: Some("src/lib.rs".to_string()),
                body: "pub fn lib() {}".to_string(),
                language: Some("rust".to_string()),
            }));
        other_session_content.metadata["session_id"] = serde_json::json!("session-b");
        store.add_node(other_session_content).unwrap();

        let count = store
            .count_session_nodes(&NodeId::from("session-a"), "content")
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn get_session_interactions_returns_ordered_assistant_and_user_turns() {
        let store = GraphStore::open_memory().unwrap();

        let make_interaction = |session: &str, role: &str, content: &str| {
            let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content: content.to_string(),
                token_count: None,
            }));
            node.metadata["session_id"] = serde_json::json!(session);
            node
        };

        // Session A: user, assistant, user
        store
            .add_node(make_interaction("sess-a", "user", "Hello"))
            .unwrap();
        store
            .add_node(make_interaction("sess-a", "assistant", "Hi!"))
            .unwrap();
        store
            .add_node(make_interaction("sess-a", "user", "Bye"))
            .unwrap();

        // Session B: one assistant turn
        store
            .add_node(make_interaction("sess-b", "assistant", "Only reply"))
            .unwrap();

        let a_turns = store.get_session_interactions("sess-a").unwrap();
        assert_eq!(a_turns.len(), 3);
        let a_roles: Vec<&str> = a_turns
            .iter()
            .map(|n| {
                if let NodeType::Interaction(ref d) = n.node_type {
                    d.role.as_str()
                } else {
                    unreachable!()
                }
            })
            .collect();
        assert_eq!(a_roles, ["user", "assistant", "user"]);
        let a_contents: Vec<&str> = a_turns
            .iter()
            .map(|n| {
                if let NodeType::Interaction(ref d) = n.node_type {
                    d.content.as_str()
                } else {
                    unreachable!()
                }
            })
            .collect();
        assert_eq!(a_contents, ["Hello", "Hi!", "Bye"]);

        let b_turns = store.get_session_interactions("sess-b").unwrap();
        assert_eq!(b_turns.len(), 1);
        if let NodeType::Interaction(ref d) = b_turns[0].node_type {
            assert_eq!(d.role, "assistant");
            assert_eq!(d.content, "Only reply");
        } else {
            unreachable!()
        }

        let empty = store.get_session_interactions("nonexistent").unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn delete_node_removes_from_store() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "deleteme".to_string(),
            token_count: None,
        }));
        let id = node.id.clone();
        store.add_node(node).unwrap();

        store.delete_node(&id).unwrap();

        assert!(store.get_node(&id).is_err());

        let indices = store.node_indices.read().unwrap();
        assert!(!indices.contains_key(&id));

        let graph = store.graph.read().unwrap();
        assert_eq!(graph.node_count(), 0);
    }

    #[test]
    fn delete_session_subgraph_removes_agent_and_scoped_nodes() {
        use crate::nodes::AgentData;

        let store = GraphStore::open_memory().unwrap();
        let sid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";

        let mut agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "t".to_string(),
            model: "m".to_string(),
            system_prompt: None,
            status: "idle".to_string(),
        }));
        agent.id = NodeId::from(sid);
        agent.metadata["session_id"] = serde_json::json!(sid);
        store.add_node(agent).unwrap();

        let mut i1 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "hi".to_string(),
            token_count: None,
        }));
        i1.metadata["session_id"] = serde_json::json!(sid);
        store.add_node(i1).unwrap();

        let removed = store.delete_session_subgraph(sid).unwrap();
        assert!(removed >= 2);

        assert!(store.get_node(&NodeId::from(sid)).is_err());
        assert!(store.get_session_interactions(sid).unwrap().is_empty());
    }

    #[test]
    fn update_nonexistent_node_returns_error() {
        let store = GraphStore::open_memory().unwrap();
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "ghost".to_string(),
            token_count: None,
        }));
        let result = store.update_node(&NodeId::from("nonexistent"), node);
        assert!(result.is_err());
    }

    #[test]
    fn add_and_get_edge_roundtrip() {
        let store = GraphStore::open_memory().unwrap();

        let n1 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hello".to_string(),
            token_count: None,
        }));
        let n2 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "Hi!".to_string(),
            token_count: None,
        }));
        let n1_id = n1.id.clone();
        let n2_id = n2.id.clone();
        store.add_node(n1).unwrap();
        store.add_node(n2).unwrap();

        let edge =
            GraphEdge::new(EdgeType::RespondsTo, n2_id.clone(), n1_id.clone()).with_weight(0.8);
        let edge_id = edge.id.clone();
        let returned_id = store.add_edge(edge).unwrap();
        assert_eq!(returned_id, edge_id);

        let fetched = store.get_edge(&edge_id).unwrap();
        assert_eq!(fetched.edge_type, EdgeType::RespondsTo);
        assert_eq!(fetched.source, n2_id);
        assert_eq!(fetched.target, n1_id);
        assert!((fetched.weight - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn get_nonexistent_edge_returns_error() {
        let store = GraphStore::open_memory().unwrap();
        let result = store.get_edge(&EdgeId::from("nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn add_edge_updates_petgraph() {
        let store = GraphStore::open_memory().unwrap();

        let n1 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "a".to_string(),
            token_count: None,
        }));
        let n2 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "b".to_string(),
            token_count: None,
        }));
        let n1_id = n1.id.clone();
        let n2_id = n2.id.clone();
        store.add_node(n1).unwrap();
        store.add_node(n2).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                n2_id.clone(),
                n1_id.clone(),
            ))
            .unwrap();

        let graph = store.graph.read().unwrap();
        assert_eq!(graph.edge_count(), 1);
    }

    #[test]
    fn pagerank_known_topology() {
        let store = GraphStore::open_memory().unwrap();

        let a = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "hub".to_string(),
            token_count: None,
        }));
        let b = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "spoke1".to_string(),
            token_count: None,
        }));
        let c = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "spoke2".to_string(),
            token_count: None,
        }));
        let d = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "spoke3".to_string(),
            token_count: None,
        }));

        let a_id = a.id.clone();
        let b_id = b.id.clone();
        let c_id = c.id.clone();
        let d_id = d.id.clone();

        store.add_node(a).unwrap();
        store.add_node(b).unwrap();
        store.add_node(c).unwrap();
        store.add_node(d).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                b_id.clone(),
                a_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                c_id.clone(),
                a_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                d_id.clone(),
                a_id.clone(),
            ))
            .unwrap();

        let scores = store.pagerank().unwrap();
        assert!(!scores.is_empty());

        let a_score = scores.iter().find(|(id, _)| *id == a_id).unwrap().1;
        let b_score = scores.iter().find(|(id, _)| *id == b_id).unwrap().1;
        assert!(
            a_score > b_score,
            "hub should rank higher than spokes: a={a_score} b={b_score}"
        );
    }

    #[test]
    fn pagerank_empty_graph() {
        let store = GraphStore::open_memory().unwrap();
        let scores = store.pagerank().unwrap();
        assert!(scores.is_empty());
    }

    #[test]
    fn subgraph_returns_nodes_and_edges_within_depth() {
        let store = GraphStore::open_memory().unwrap();

        let a = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "a".to_string(),
            token_count: None,
        }));
        let b = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "b".to_string(),
            token_count: None,
        }));
        let c = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: None,
            body: "c".to_string(),
            language: None,
        }));
        let d = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: None,
            body: "d".to_string(),
            language: None,
        }));

        let a_id = a.id.clone();
        let b_id = b.id.clone();
        let c_id = c.id.clone();
        let d_id = d.id.clone();

        store.add_node(a).unwrap();
        store.add_node(b).unwrap();
        store.add_node(c).unwrap();
        store.add_node(d).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                a_id.clone(),
                b_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                b_id.clone(),
                c_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                c_id.clone(),
                d_id.clone(),
            ))
            .unwrap();

        let (nodes, edges) = store.subgraph(&a_id, 1).unwrap();
        assert_eq!(nodes.len(), 2);
        assert_eq!(edges.len(), 1);

        let (nodes, edges) = store.subgraph(&a_id, 2).unwrap();
        assert_eq!(nodes.len(), 3);
        assert_eq!(edges.len(), 2);
    }

    #[test]
    fn conversation_thread_walks_backwards() {
        let store = GraphStore::open_memory().unwrap();

        let make_msg = |role: &str, content: &str| {
            GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content: content.to_string(),
                token_count: None,
            }))
        };

        let msg1 = make_msg("user", "Hello");
        let msg2 = make_msg("assistant", "Hi there!");
        let msg3 = make_msg("user", "How are you?");
        let msg4 = make_msg("assistant", "I'm good!");
        let msg5 = make_msg("user", "Great");

        let ids: Vec<NodeId> = vec![
            msg1.id.clone(),
            msg2.id.clone(),
            msg3.id.clone(),
            msg4.id.clone(),
            msg5.id.clone(),
        ];

        store.add_node(msg1).unwrap();
        store.add_node(msg2).unwrap();
        store.add_node(msg3).unwrap();
        store.add_node(msg4).unwrap();
        store.add_node(msg5).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                ids[1].clone(),
                ids[0].clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                ids[2].clone(),
                ids[1].clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                ids[3].clone(),
                ids[2].clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                ids[4].clone(),
                ids[3].clone(),
            ))
            .unwrap();

        let thread = store.conversation_thread(&ids[4]).unwrap();

        assert_eq!(thread.len(), 5);
        assert_eq!(thread[0].id, ids[4]);
        assert_eq!(thread[1].id, ids[3]);
        assert_eq!(thread[2].id, ids[2]);
        assert_eq!(thread[3].id, ids[1]);
        assert_eq!(thread[4].id, ids[0]);
    }

    #[test]
    fn conversation_thread_single_message() {
        let store = GraphStore::open_memory().unwrap();
        let msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "lonely".to_string(),
            token_count: None,
        }));
        let id = msg.id.clone();
        store.add_node(msg).unwrap();

        let thread = store.conversation_thread(&id).unwrap();
        assert_eq!(thread.len(), 1);
        assert_eq!(thread[0].id, id);
    }

    #[test]
    fn get_session_chain_returns_chronological_interactions() {
        let store = GraphStore::open_memory().unwrap();
        let session_id = "test-session-abc";

        let mut msg1 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "first message".to_string(),
            token_count: None,
        }));
        msg1.metadata["session_id"] = serde_json::json!(session_id);
        let id1 = store.add_node(msg1).unwrap();

        let mut msg2 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "response".to_string(),
            token_count: None,
        }));
        msg2.metadata["session_id"] = serde_json::json!(session_id);
        let id2 = store.add_node(msg2).unwrap();

        let mut other = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "other session".to_string(),
            token_count: None,
        }));
        other.metadata["session_id"] = serde_json::json!("other-session");
        store.add_node(other).unwrap();

        let chain = store.get_session_chain(session_id).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].id, id1);
        assert_eq!(chain[1].id, id2);
    }

    #[test]
    fn get_session_chain_empty_for_unknown_session() {
        let store = GraphStore::open_memory().unwrap();
        let chain = store.get_session_chain("nonexistent").unwrap();
        assert!(chain.is_empty());
    }

    #[test]
    fn traverse_bfs_with_depth() {
        let store = GraphStore::open_memory().unwrap();

        let make_content = |name: &str| {
            GraphNode::new(NodeType::Content(crate::nodes::ContentData {
                content_type: "file".to_string(),
                path: Some(name.to_string()),
                body: "".to_string(),
                language: None,
            }))
        };

        let a = make_content("a");
        let a_id = a.id.clone();
        let b = make_content("b");
        let b_id = b.id.clone();
        let c = make_content("c");
        let c_id = c.id.clone();
        let d = make_content("d");
        let d_id = d.id.clone();

        store.add_node(a).unwrap();
        store.add_node(b).unwrap();
        store.add_node(c).unwrap();
        store.add_node(d).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::Contains,
                a_id.clone(),
                b_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::Contains,
                b_id.clone(),
                c_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::Contains,
                c_id.clone(),
                d_id.clone(),
            ))
            .unwrap();

        let depth1 = store.traverse(&a_id, &[EdgeType::Contains], 1).unwrap();
        assert_eq!(depth1.len(), 1);
        assert_eq!(depth1[0].0.id, b_id);
        assert_eq!(depth1[0].1, 1);

        let depth2 = store.traverse(&a_id, &[EdgeType::Contains], 2).unwrap();
        assert_eq!(depth2.len(), 2);

        let all = store.traverse(&a_id, &[EdgeType::Contains], 10).unwrap();
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn traverse_filters_edge_types() {
        let store = GraphStore::open_memory().unwrap();

        let a = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "a".to_string(),
            token_count: None,
        }));
        let b = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "b".to_string(),
            token_count: None,
        }));
        let c = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: None,
            body: "c".to_string(),
            language: None,
        }));

        let a_id = a.id.clone();
        let b_id = b.id.clone();
        let c_id = c.id.clone();
        store.add_node(a).unwrap();
        store.add_node(b).unwrap();
        store.add_node(c).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                a_id.clone(),
                b_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(EdgeType::Reads, a_id.clone(), c_id.clone()))
            .unwrap();

        let result = store.traverse(&a_id, &[EdgeType::RespondsTo], 5).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0.id, b_id);
    }

    #[test]
    fn neighbors_outgoing() {
        let store = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(crate::nodes::AgentData {
            name: "coder".to_string(),
            model: "claude".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let content1 = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: Some("a.rs".to_string()),
            body: "code".to_string(),
            language: Some("rust".to_string()),
        }));
        let content2 = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: Some("b.rs".to_string()),
            body: "more code".to_string(),
            language: Some("rust".to_string()),
        }));
        let agent_id = agent.id.clone();
        let c1_id = content1.id.clone();
        let c2_id = content2.id.clone();
        store.add_node(agent).unwrap();
        store.add_node(content1).unwrap();
        store.add_node(content2).unwrap();

        store
            .add_edge(GraphEdge::new(
                EdgeType::Reads,
                agent_id.clone(),
                c1_id.clone(),
            ))
            .unwrap();
        store
            .add_edge(GraphEdge::new(
                EdgeType::Modifies,
                agent_id.clone(),
                c2_id.clone(),
            ))
            .unwrap();

        let all = store
            .neighbors(&agent_id, None, Direction::Outgoing)
            .unwrap();
        assert_eq!(all.len(), 2);

        let reads = store
            .neighbors(&agent_id, Some(EdgeType::Reads), Direction::Outgoing)
            .unwrap();
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].id, c1_id);

        let incoming = store.neighbors(&c1_id, None, Direction::Incoming).unwrap();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].id, agent_id);
    }

    #[test]
    fn delete_node_cascades_edges() {
        let store = GraphStore::open_memory().unwrap();

        let n1 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "msg1".to_string(),
            token_count: None,
        }));
        let n2 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "msg2".to_string(),
            token_count: None,
        }));
        let n3 = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "msg3".to_string(),
            token_count: None,
        }));
        let n1_id = n1.id.clone();
        let n2_id = n2.id.clone();
        let n3_id = n3.id.clone();
        store.add_node(n1).unwrap();
        store.add_node(n2).unwrap();
        store.add_node(n3).unwrap();

        let e1 = GraphEdge::new(EdgeType::RespondsTo, n2_id.clone(), n1_id.clone());
        let e2 = GraphEdge::new(EdgeType::RespondsTo, n3_id.clone(), n2_id.clone());
        let e1_id = e1.id.clone();
        let e2_id = e2.id.clone();
        store.add_edge(e1).unwrap();
        store.add_edge(e2).unwrap();

        store.delete_node(&n2_id).unwrap();

        assert!(store.get_edge(&e1_id).is_err());
        assert!(store.get_edge(&e2_id).is_err());

        let graph = store.graph.read().unwrap();
        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn graph_store_is_send_and_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<GraphStore>();
        assert_sync::<GraphStore>();
    }

    #[test]
    fn concurrent_reads_and_writes() {
        use std::sync::Arc;
        use std::thread;

        let store = Arc::new(GraphStore::open_memory().unwrap());
        let mut handles = Vec::new();

        for i in 0..10 {
            let store = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                let node = GraphNode::new(NodeType::Interaction(InteractionData {
                    role: "user".to_string(),
                    content: format!("message {i}"),
                    token_count: None,
                }));
                store.add_node(node).unwrap();
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        let graph = store.graph.read().unwrap();
        assert_eq!(graph.node_count(), 10);

        let indices: Vec<NodeId> = store.node_indices.read().unwrap().keys().cloned().collect();

        let mut read_handles = Vec::new();
        for id in indices {
            let store = Arc::clone(&store);
            read_handles.push(thread::spawn(move || {
                let node = store.get_node(&id).unwrap();
                assert!(matches!(node.node_type, NodeType::Interaction(_)));
            }));
        }

        for h in read_handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn open_file_creates_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let store = GraphStore::open(db_path.to_str().unwrap()).unwrap();
        let conn = store.pool.get().unwrap();

        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='nodes'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn open_file_sets_wal_journal_mode() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("new_wal_test.db");
        let store = GraphStore::open(db_path.to_str().unwrap()).unwrap();
        let conn = store.pool.get().unwrap();

        let journal_mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |row| row.get(0))
            .unwrap();
        assert_eq!(journal_mode.to_lowercase(), "wal");
    }

    use crate::nodes::{TaskData, TaskStatus};

    #[test]
    fn list_nodes_by_type_filters_by_session_and_metadata() {
        let store = GraphStore::open_memory().unwrap();

        // Seed Task nodes across two sessions with varying status
        let mut task_a_failed = GraphNode::new(NodeType::Task(TaskData {
            title: "Fix auth".to_string(),
            description: "Fix the auth bug".to_string(),
            status: TaskStatus::Failed,
            priority: Some(1),
        }));
        task_a_failed.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(task_a_failed).unwrap();

        let mut task_a_pending = GraphNode::new(NodeType::Task(TaskData {
            title: "Write tests".to_string(),
            description: "Add coverage".to_string(),
            status: TaskStatus::Pending,
            priority: None,
        }));
        task_a_pending.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(task_a_pending).unwrap();

        let mut task_b_failed = GraphNode::new(NodeType::Task(TaskData {
            title: "Deploy".to_string(),
            description: "Deploy to prod".to_string(),
            status: TaskStatus::Failed,
            priority: Some(2),
        }));
        task_b_failed.metadata["session_id"] = serde_json::json!("session-b");
        store.add_node(task_b_failed).unwrap();

        // Also add a non-Task node in session-a to verify type filter
        let mut content_node = GraphNode::new(NodeType::Content(crate::nodes::ContentData {
            content_type: "file".to_string(),
            path: Some("src/lib.rs".to_string()),
            body: "code".to_string(),
            language: Some("rust".to_string()),
        }));
        content_node.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(content_node).unwrap();

        // Filter: task + session-a + status=failed → should return exactly 1
        let nodes = store
            .list_nodes_by_type(
                "task",
                Some("session-a"),
                Some(&serde_json::json!({"status": "failed"})),
                10,
            )
            .unwrap();
        assert_eq!(nodes.len(), 1);
        assert!(matches!(nodes[0].node_type, NodeType::Task(_)));

        // Filter: task + session-a (no metadata filter) → should return 2
        let nodes = store
            .list_nodes_by_type("task", Some("session-a"), None, 10)
            .unwrap();
        assert_eq!(nodes.len(), 2);

        // Filter: task + no session filter → should return 3
        let nodes = store.list_nodes_by_type("task", None, None, 10).unwrap();
        assert_eq!(nodes.len(), 3);

        // Limit respected: task + no session → limit 2 → should return 2
        let nodes = store.list_nodes_by_type("task", None, None, 2).unwrap();
        assert_eq!(nodes.len(), 2);
    }

    #[test]
    fn search_knowledge_filters_by_query_entity_type_and_session() {
        let store = GraphStore::open_memory().unwrap();

        // auth function in session-a — should match "auth" query
        let mut k1 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "authenticate_user".to_string(),
            entity_type: "function".to_string(),
            summary: "Handles user auth via JWT tokens".to_string(),
            confidence: 0.9,
        }));
        k1.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(k1).unwrap();

        // graph concept in session-a — should NOT match "auth"
        let mut k2 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "GraphStore".to_string(),
            entity_type: "concept".to_string(),
            summary: "Dual-write persistence layer".to_string(),
            confidence: 0.95,
        }));
        k2.metadata["session_id"] = serde_json::json!("session-a");
        store.add_node(k2).unwrap();

        // auth function in session-b — should match "auth" but filtered out by session
        let mut k3 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "auth_middleware".to_string(),
            entity_type: "function".to_string(),
            summary: "Middleware for request authentication".to_string(),
            confidence: 0.85,
        }));
        k3.metadata["session_id"] = serde_json::json!("session-b");
        store.add_node(k3).unwrap();

        // auth + session-a → should return k1 only
        let nodes = store
            .search_knowledge("auth", None, Some("session-a"), 10)
            .unwrap();
        assert_eq!(nodes.len(), 1);
        let NodeType::Knowledge(data) = &nodes[0].node_type else {
            panic!("expected Knowledge")
        };
        assert!(data.summary.contains("auth") || data.entity.contains("auth"));

        // auth + no session filter → should return k1 and k3
        let nodes = store.search_knowledge("auth", None, None, 10).unwrap();
        assert_eq!(nodes.len(), 2);

        // auth + entity_type=concept → should return nothing (k1/k3 are functions)
        let nodes = store
            .search_knowledge("auth", Some("concept"), None, 10)
            .unwrap();
        assert_eq!(nodes.len(), 0);

        // "graphstore" (case-insensitive) → should return k2
        let nodes = store
            .search_knowledge("graphstore", None, None, 10)
            .unwrap();
        assert_eq!(nodes.len(), 1);

        // Limit respected
        let nodes = store.search_knowledge("auth", None, None, 1).unwrap();
        assert_eq!(nodes.len(), 1);
    }

    #[test]
    fn test_store_and_retrieve_embedding() {
        let store = GraphStore::open_memory().unwrap();
        let node_id = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "test_entity".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();

        let embedding: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        store.set_embedding(&node_id, &embedding).unwrap();

        let retrieved = store.get_embedding(&node_id).unwrap();
        assert!(retrieved.is_some());
        let retrieved = retrieved.unwrap();
        assert_eq!(retrieved.len(), 5);
        assert!((retrieved[0] - 0.1).abs() < f32::EPSILON);
        assert!((retrieved[4] - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_get_embedding_returns_none_when_not_set() {
        let store = GraphStore::open_memory().unwrap();
        let node_id = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "no_embedding".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();

        let retrieved = store.get_embedding(&node_id).unwrap();
        assert!(retrieved.is_none());
    }

    #[test]
    fn test_get_all_embeddings() {
        let store = GraphStore::open_memory().unwrap();

        let id1 = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "e1".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();
        let id2 = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "e2".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();
        let _id3 = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "no_embed".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();

        store.set_embedding(&id1, &[1.0, 2.0, 3.0]).unwrap();
        store.set_embedding(&id2, &[4.0, 5.0, 6.0]).unwrap();

        let all = store.get_all_embeddings().unwrap();
        assert_eq!(all.len(), 2);
        assert!(all.iter().any(|(id, _)| *id == id1));
        assert!(all.iter().any(|(id, _)| *id == id2));
    }

    #[test]
    fn test_embedding_roundtrip_large_vector() {
        let store = GraphStore::open_memory().unwrap();
        let node_id = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "large".to_string(),
                entity_type: "function".to_string(),
                summary: "test".to_string(),
                confidence: 0.9,
            })))
            .unwrap();

        // 1536 dimensions matches OpenAI ada-002
        let embedding: Vec<f32> = (0..1536).map(|i| i as f32 * 0.001).collect();
        store.set_embedding(&node_id, &embedding).unwrap();

        let retrieved = store.get_embedding(&node_id).unwrap().unwrap();
        assert_eq!(retrieved.len(), 1536);
        assert!((retrieved[0] - 0.0).abs() < f32::EPSILON);
        assert!((retrieved[1535] - 1.535).abs() < 0.001);
    }

    #[test]
    fn test_delete_node_removes_embedding() {
        let store = GraphStore::open_memory().unwrap();
        let node_id = store
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "cascade_test".to_string(),
                entity_type: "function".to_string(),
                summary: "will be deleted".to_string(),
                confidence: 0.8,
            })))
            .unwrap();

        store.set_embedding(&node_id, &[1.0, 2.0, 3.0]).unwrap();

        assert!(store.get_embedding(&node_id).unwrap().is_some());

        store.delete_node(&node_id).unwrap();

        let all = store.get_all_embeddings().unwrap();
        assert!(all.iter().all(|(id, _)| *id != node_id));
    }

    #[test]
    fn list_pinned_knowledge_empty_store() {
        let store = GraphStore::open_memory().unwrap();
        let nodes = store.list_pinned_knowledge(10).unwrap();
        assert!(nodes.is_empty());
    }

    #[test]
    fn list_pinned_knowledge_returns_only_pinned() {
        let store = GraphStore::open_memory().unwrap();

        // k1: pinned
        let mut k1 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "rule-a".to_string(),
            entity_type: "convention".to_string(),
            summary: "Always use absolute paths".to_string(),
            confidence: 1.0,
        }));
        k1.metadata["pinned"] = serde_json::json!(true);
        store.add_node(k1).unwrap();

        // k2: not pinned (has session_id instead)
        let mut k2 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "workflow.rs".to_string(),
            entity_type: "file".to_string(),
            summary: "Agent loop".to_string(),
            confidence: 0.9,
        }));
        k2.metadata["session_id"] = serde_json::json!("s1");
        store.add_node(k2).unwrap();

        // k3: pinned
        let mut k3 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "rule-b".to_string(),
            entity_type: "convention".to_string(),
            summary: "Never unwrap in production".to_string(),
            confidence: 1.0,
        }));
        k3.metadata["pinned"] = serde_json::json!(true);
        store.add_node(k3).unwrap();

        let nodes = store.list_pinned_knowledge(10).unwrap();
        assert_eq!(nodes.len(), 2);
        let entities: Vec<&str> = nodes
            .iter()
            .map(|n| {
                if let NodeType::Knowledge(ref kd) = n.node_type {
                    kd.entity.as_str()
                } else {
                    unreachable!()
                }
            })
            .collect();
        assert!(entities.contains(&"rule-a"));
        assert!(entities.contains(&"rule-b"));
    }

    #[test]
    fn list_pinned_knowledge_respects_limit() {
        let store = GraphStore::open_memory().unwrap();

        // Create 3 pinned nodes
        for i in 1..=3 {
            let mut node = GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: format!("rule-{}", i),
                entity_type: "convention".to_string(),
                summary: "Test rule".to_string(),
                confidence: 1.0,
            }));
            node.metadata["pinned"] = serde_json::json!(true);
            store.add_node(node).unwrap();
        }

        let nodes = store.list_pinned_knowledge(2).unwrap();
        assert_eq!(nodes.len(), 2);
    }

    #[test]
    fn import_from_adds_new_nodes_and_edges() {
        let store = GraphStore::open_memory().unwrap();

        // Build a second database (the "source") with one node and one edge
        let dir = tempfile::tempdir().unwrap();
        let source_path = dir.path().join("source.db");
        {
            let src = rusqlite::Connection::open(&source_path).unwrap();
            src.execute_batch(
                "CREATE TABLE nodes (
                    id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    data TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE edges (
                    id TEXT PRIMARY KEY,
                    edge_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );",
            )
            .unwrap();

            let now = chrono::Utc::now().to_rfc3339();
            let data = serde_json::json!({
                "type": "Knowledge",
                "entity": "test",
                "entity_type": "concept",
                "summary": "imported",
                "confidence": 1.0
            });
            src.execute(
                "INSERT INTO nodes (id, node_type, data, metadata, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    "import-node-1",
                    "knowledge",
                    data.to_string(),
                    "{}",
                    &now,
                    &now,
                ],
            )
            .unwrap();
            let data2 = serde_json::json!({
                "type": "Knowledge",
                "entity": "target",
                "entity_type": "concept",
                "summary": "imported",
                "confidence": 1.0
            });
            src.execute(
                "INSERT INTO nodes (id, node_type, data, metadata, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    "import-node-2",
                    "knowledge",
                    data2.to_string(),
                    "{}",
                    &now,
                    &now,
                ],
            )
            .unwrap();
            src.execute(
                "INSERT INTO edges (id, edge_type, source_id, target_id, weight, metadata, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    "import-edge-1",
                    "relates_to",
                    "import-node-1",
                    "import-node-2",
                    1.0f64,
                    "{}",
                    &now,
                ],
            )
            .unwrap();
        }

        // First import — everything is new
        let counts = store.import_from(&source_path).unwrap();
        assert_eq!(counts.nodes_added, 2);
        assert_eq!(counts.nodes_skipped, 0);
        assert_eq!(counts.edges_added, 1);
        assert_eq!(counts.edges_skipped, 0);

        let node_count_1 = store.node_count_db().unwrap();
        let edge_count_1 = store.edge_count_db().unwrap();

        // Second import — everything skipped
        let counts = store.import_from(&source_path).unwrap();
        assert_eq!(counts.nodes_added, 0);
        assert_eq!(counts.nodes_skipped, 2);
        assert_eq!(counts.edges_added, 0);
        assert_eq!(counts.edges_skipped, 1);

        let node_count_2 = store.node_count_db().unwrap();
        let edge_count_2 = store.edge_count_db().unwrap();
        assert_eq!(node_count_2, node_count_1);
        assert_eq!(edge_count_2, edge_count_1);

        // Imported nodes are reachable through the in-memory petgraph index
        let n1 = store.get_node(&NodeId::from("import-node-1")).unwrap();
        let n2 = store.get_node(&NodeId::from("import-node-2")).unwrap();
        let neighbors = store
            .neighbors(&n1.id, None, petgraph::Direction::Outgoing)
            .unwrap();
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0].id, n2.id);
    }

    #[test]
    fn import_from_skips_edges_with_missing_nodes() {
        let store = GraphStore::open_memory().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let source_path = dir.path().join("bad_edges.db");
        {
            let src = rusqlite::Connection::open(&source_path).unwrap();
            src.execute_batch(
                "CREATE TABLE nodes (
                    id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    data TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE edges (
                    id TEXT PRIMARY KEY,
                    edge_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );",
            )
            .unwrap();

            let now = chrono::Utc::now().to_rfc3339();
            // One node and one edge referencing a non-existent node
            let lonely_data = serde_json::json!({
                "type": "Knowledge",
                "entity": "lonely",
                "entity_type": "concept",
                "summary": "alone",
                "confidence": 0.5
            });
            src.execute(
                "INSERT INTO nodes (id, node_type, data, metadata, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    "lonely-node",
                    "knowledge",
                    lonely_data.to_string(),
                    "{}",
                    &now,
                    &now,
                ],
            )
            .unwrap();
            // Edge whose target does not exist anywhere
            src.execute(
                "INSERT INTO edges (id, edge_type, source_id, target_id, weight, metadata, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    "ghost-edge",
                    "relates_to",
                    "lonely-node",
                    "missing-node",
                    1.0f64,
                    "{}",
                    &now,
                ],
            )
            .unwrap();
        }

        let counts = store.import_from(&source_path).unwrap();
        assert_eq!(counts.nodes_added, 1);
        assert_eq!(counts.nodes_skipped, 0);
        // Edge skipped because target node doesn't exist
        assert_eq!(counts.edges_added, 0);
        assert_eq!(counts.edges_skipped, 1);
    }
}
