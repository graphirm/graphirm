// Context engine: graph-native relevance scoring and context window building

use std::collections::{HashMap, HashSet, VecDeque};

use chrono::{Duration, Utc};
use serde::Deserialize;

#[cfg(test)]
use graphirm_graph::{AgentData, ContentData, GraphEdge, KnowledgeData, TaskData};
use graphirm_graph::{
    Direction, EdgeType, GraphNode, GraphStore, InteractionData, NodeId, NodeType,
};
use graphirm_llm::LlmMessage;

use crate::context_stats::ContextStats;
use crate::error::AgentError;

/// Maximum BFS traversal depth when computing graph-distance scores.
const BFS_MAX_DEPTH: usize = 10;

#[derive(Debug, Clone, Deserialize)]
pub struct EdgeWeights {
    #[serde(default = "default_modifies")]
    pub modifies: f64,
    #[serde(default = "default_produces")]
    pub produces: f64,
    #[serde(default = "default_reads")]
    pub reads: f64,
    #[serde(default = "default_relates_to")]
    pub relates_to: f64,
    #[serde(default = "default_responds_to")]
    pub responds_to: f64,
    #[serde(default = "default_other")]
    pub other: f64,
}

fn default_modifies() -> f64 {
    1.0
}
fn default_produces() -> f64 {
    0.8
}
fn default_reads() -> f64 {
    0.6
}
fn default_relates_to() -> f64 {
    0.4
}
fn default_responds_to() -> f64 {
    0.3
}
fn default_other() -> f64 {
    0.1
}

impl Default for EdgeWeights {
    fn default() -> Self {
        Self {
            modifies: 1.0,
            produces: 0.8,
            reads: 0.6,
            relates_to: 0.4,
            responds_to: 0.3,
            other: 0.1,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ContextConfig {
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    /// How many recent context units stay in the window ahead of the scored fill.
    /// A unit is one interaction, or one tool exchange: the assistant that has
    /// tool calls, plus every later result whose id matches. The count is not a
    /// raw node count, so the tail cannot start on a result whose call is outside it.
    #[serde(default = "default_guaranteed_recent_turns")]
    pub guaranteed_recent_turns: usize,
    /// Largest share of `max_tokens` the reserved tail may use.
    /// The newest unit is still kept whole when it alone exceeds this share,
    /// including when it exceeds the whole budget.
    #[serde(default = "default_tail_max_fraction")]
    pub tail_max_fraction: f64,
    #[serde(default = "default_max_content_nodes")]
    pub max_content_nodes: usize,
    #[serde(default = "default_recency_decay")]
    pub recency_decay: f64,
    /// When true, `score_node` uses only the recency term. Edge weight, graph
    /// distance, and PageRank stay in the function and are not applied.
    #[serde(default)]
    pub recency_only: bool,
    #[serde(default)]
    pub edge_weights: EdgeWeights,
    /// When true, `build_context` will trigger compaction of old nodes that
    /// exceed the token budget.
    // TODO(phase-6-followup): auto-trigger compact_context when enable_compaction=true
    #[serde(default = "default_enable_compaction")]
    pub enable_compaction: bool,
    /// Threshold ratio (0.0-1.0) of max_tokens that triggers auto-compaction.
    /// When context exceeds this ratio, older nodes are selected for compaction.
    #[serde(default = "default_compaction_threshold")]
    pub compaction_threshold: f64,
    /// When set, assistant Interaction nodes with segments are reconstructed using
    /// only the segment types in this list. `None` includes all content (default behavior).
    #[serde(default)]
    pub segment_filter: Option<Vec<String>>,
}

fn default_max_tokens() -> usize {
    128_000
}
fn default_system_prompt() -> String {
    "You are a helpful coding assistant.".to_string()
}
fn default_guaranteed_recent_turns() -> usize {
    4
}
fn default_tail_max_fraction() -> f64 {
    0.5
}
fn default_max_content_nodes() -> usize {
    20
}
fn default_recency_decay() -> f64 {
    0.1
}
fn default_enable_compaction() -> bool {
    false
}
fn default_compaction_threshold() -> f64 {
    0.80
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            max_tokens: 128_000,
            system_prompt: "You are a helpful coding assistant.".to_string(),
            guaranteed_recent_turns: 4,
            tail_max_fraction: 0.5,
            max_content_nodes: 20,
            recency_decay: 0.1,
            recency_only: false,
            edge_weights: EdgeWeights::default(),
            enable_compaction: false,
            compaction_threshold: 0.80,
            segment_filter: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScoredNode {
    pub node: GraphNode,
    pub score: f64,
    pub token_estimate: usize,
}

#[derive(Debug, Clone)]
pub struct ContextWindow {
    pub system: LlmMessage,
    pub messages: Vec<LlmMessage>,
    pub total_tokens: usize,
}

/// Extract the primary text content from any GraphNode variant.
pub fn get_text_content(node: &GraphNode) -> &str {
    match &node.node_type {
        NodeType::Interaction(data) => &data.content,
        NodeType::Content(data) => &data.body,
        NodeType::Knowledge(data) => &data.summary,
        NodeType::Agent(data) => data.system_prompt.as_deref().unwrap_or(""),
        NodeType::Task(data) => &data.description,
    }
}

/// Convert a GraphNode into an LlmMessage.
///
/// Handles all Interaction roles (user, assistant, assistant+tool_calls, tool results, system)
/// as well as Content and Knowledge nodes. Returns None for Agent/Task nodes.
pub fn node_to_message(node: &GraphNode) -> Option<LlmMessage> {
    use graphirm_llm::{ContentPart, Role};

    match &node.node_type {
        NodeType::Interaction(data) => match data.role.as_str() {
            "user" => Some(LlmMessage::human(&data.content)),
            "system" => Some(LlmMessage::system(&data.content)),
            "assistant" => {
                // Reconstruct tool call parts from metadata if present
                let tool_calls: Vec<(String, String, serde_json::Value)> = node
                    .metadata
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| {
                                let id = v.get("id")?.as_str()?.to_string();
                                let name = v.get("name")?.as_str()?.to_string();
                                let arguments = v
                                    .get("arguments")
                                    .cloned()
                                    .unwrap_or(serde_json::Value::Null);
                                Some((id, name, arguments))
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                if tool_calls.is_empty() {
                    Some(LlmMessage::assistant(&data.content))
                } else {
                    let mut content = Vec::new();
                    if !data.content.is_empty() {
                        content.push(ContentPart::text(data.content.clone()));
                    }
                    for (id, name, arguments) in tool_calls {
                        content.push(ContentPart::tool_call(id, name, arguments));
                    }
                    Some(LlmMessage::new(Role::Assistant, content))
                }
            }
            "tool" => {
                let tool_call_id = node
                    .metadata
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let is_error = node
                    .metadata
                    .get("is_error")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Some(LlmMessage::tool_result(
                    tool_call_id,
                    cap_window_text(&data.content).into_owned(),
                    is_error,
                ))
            }
            _ => None,
        },
        NodeType::Content(data) => {
            let body = cap_window_text(&data.body);
            let label = match &data.path {
                Some(path) => format!("[File: {}]\n{}", path, body),
                None => format!("[Content: {}]\n{}", data.content_type, body),
            };
            Some(LlmMessage::human(label))
        }
        NodeType::Knowledge(data) => {
            if node.is_dismissed() {
                return None;
            }
            Some(LlmMessage::human(format!(
                "[Knowledge: {} ({})]\n{}",
                data.entity, data.entity_type, data.summary
            )))
        }
        _ => None,
    }
}

/// Convert a GraphNode to an LlmMessage, optionally filtering to specific segment types.
///
/// For assistant `Interaction` nodes with `metadata["segmented"] = true` and when
/// `segment_filter` is `Some`, queries the graph for child `Content` nodes (via Contains
/// edges), keeps only those whose `content_type` is in the filter list, and reconstructs
/// the message from the matching segments in order. Falls back to `node_to_message` for
/// all other nodes or when no filter is set.
pub fn node_to_message_filtered(
    node: &GraphNode,
    store: &GraphStore,
    segment_filter: Option<&[String]>,
) -> Option<LlmMessage> {
    let is_segmented = matches!(&node.node_type, NodeType::Interaction(data) if data.role == "assistant")
        && node
            .metadata
            .get("segmented")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    let Some(filter) = segment_filter else {
        return node_to_message(node);
    };

    if !is_segmented {
        return node_to_message(node);
    }

    // Get all edges touching this node and find outgoing Contains edges
    let edges = match store.edges_for_node(&node.id) {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!(node_id = %node.id, error = %e, "Failed to query segment edges — falling back to raw content");
            return node_to_message(node);
        }
    };

    let mut segment_edges: Vec<_> = edges
        .iter()
        .filter(|e| e.edge_type == EdgeType::Contains && e.source == node.id)
        .collect();

    // Sort by the "order" field in edge metadata so segments are concatenated in order
    segment_edges.sort_by_key(|e| {
        e.metadata
            .get("order")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
    });

    let mut text_parts = Vec::new();
    for edge in segment_edges {
        let child_node = match store.get_node(&edge.target) {
            Ok(n) => n,
            Err(e) => {
                tracing::warn!(node_id = %edge.target, error = %e, "Failed to fetch segment child node — skipping");
                continue;
            }
        };
        if let NodeType::Content(data) = &child_node.node_type
            && filter.iter().any(|f| f == &data.content_type)
        {
            text_parts.push(data.body.clone());
        }
    }

    if text_parts.is_empty() {
        return node_to_message(node);
    }

    Some(LlmMessage::assistant(text_parts.join("\n\n")))
}

impl EdgeWeights {
    /// Get the weight for a specific edge type.
    pub fn weight_for(&self, edge_type: EdgeType) -> f64 {
        match edge_type {
            EdgeType::Modifies => self.modifies,
            EdgeType::Produces => self.produces,
            EdgeType::Reads => self.reads,
            EdgeType::RelatesTo => self.relates_to,
            EdgeType::RespondsTo => self.responds_to,
            _ => self.other,
        }
    }
}

/// Score a node based on the types and counts of its edges.
///
/// Fetches all edges touching the node in a single DB query, then accumulates
/// the weighted sum in Rust — 1 query vs the previous 24 (12 types × 2 directions).
pub fn score_edge_weights(
    node_id: &NodeId,
    graph: &GraphStore,
    weights: &EdgeWeights,
) -> Result<f64, AgentError> {
    let edges = graph
        .edges_for_node(node_id)
        .map_err(|e| AgentError::Context(e.to_string()))?;

    let total = edges.iter().map(|e| weights.weight_for(e.edge_type)).sum();

    Ok(total)
}

/// Compute BFS shortest distances from a start node, following all edge types
/// in both directions, up to max_depth hops.
pub fn bfs_distances(
    graph: &GraphStore,
    start: &NodeId,
    max_depth: usize,
) -> Result<HashMap<NodeId, usize>, AgentError> {
    let mut distances = HashMap::new();
    distances.insert(start.clone(), 0);
    let mut queue = VecDeque::new();
    queue.push_back((start.clone(), 0_usize));

    while let Some((current, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }

        let outgoing = graph
            .neighbors(&current, None, Direction::Outgoing)
            .map_err(|e| AgentError::Context(e.to_string()))?;
        let incoming = graph
            .neighbors(&current, None, Direction::Incoming)
            .map_err(|e| AgentError::Context(e.to_string()))?;

        for neighbor in outgoing.iter().chain(incoming.iter()) {
            if !distances.contains_key(&neighbor.id) {
                distances.insert(neighbor.id.clone(), depth + 1);
                queue.push_back((neighbor.id.clone(), depth + 1));
            }
        }
    }

    Ok(distances)
}

/// Score a node based on graph distance from the current turn.
/// Formula: 1.0 / (1.0 + hops). Returns 0.0 if unreachable.
pub fn score_graph_distance(node_id: &NodeId, distances: &HashMap<NodeId, usize>) -> f64 {
    match distances.get(node_id) {
        Some(&hops) => 1.0 / (1.0 + hops as f64),
        None => 0.0,
    }
}

/// Find the most recent Interaction node linked to the agent via Produces.
pub fn find_current_turn(
    graph: &GraphStore,
    agent_id: &NodeId,
) -> Result<Option<GraphNode>, AgentError> {
    let neighbors = graph
        .neighbors(agent_id, Some(EdgeType::Produces), Direction::Outgoing)
        .map_err(|e| AgentError::Context(e.to_string()))?;

    let mut interactions: Vec<GraphNode> = neighbors
        .into_iter()
        .filter(|n| matches!(n.node_type, NodeType::Interaction(_)))
        .collect();

    interactions.sort_by_key(|a| std::cmp::Reverse(a.created_at));
    Ok(interactions.into_iter().next())
}

/// Collect Content and Knowledge nodes reachable from conversation nodes
/// via Reads, Modifies, Produces, and Summarizes edges (1 hop).
/// Collect Content and Knowledge nodes reachable from conversation nodes via
/// relevant outgoing edges (Reads, Modifies, Produces, Summarizes).
///
/// Only outgoing edges are followed by design: an outgoing edge from a turn to
/// a Content/Knowledge node means "this turn acted on that resource", which is
/// the relevant semantic direction. Incoming edges (e.g., other turns that also
/// modified the same file) are deliberately excluded to avoid pulling in
/// unrelated context.
fn collect_context_nodes(
    graph: &GraphStore,
    conversation_ids: &[NodeId],
) -> Result<Vec<GraphNode>, AgentError> {
    use crate::compact::is_compacted;
    let mut seen = std::collections::HashSet::new();
    let mut context_nodes = Vec::new();

    for conv_id in conversation_ids {
        seen.insert(conv_id.clone());
    }

    let relevant_edges = [
        EdgeType::Reads,
        EdgeType::Modifies,
        EdgeType::Produces,
        EdgeType::Summarizes,
    ];

    for conv_id in conversation_ids {
        for et in &relevant_edges {
            let neighbors = graph
                .neighbors(conv_id, Some(*et), Direction::Outgoing)
                .map_err(|e| AgentError::Context(e.to_string()))?;

            for neighbor in neighbors {
                if seen.insert(neighbor.id.clone()) {
                    if is_compacted(&neighbor) {
                        continue;
                    }
                    match &neighbor.node_type {
                        NodeType::Content(_) => {
                            context_nodes.push(neighbor);
                        }
                        NodeType::Knowledge(_) if !neighbor.is_dismissed() => {
                            context_nodes.push(neighbor);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Ok(context_nodes)
}

fn count_cross_session_relates_to(
    graph: &GraphStore,
    node_id: &NodeId,
    current_session: &str,
) -> Result<u32, AgentError> {
    let neighbors = graph
        .neighbors(node_id, Some(EdgeType::RelatesTo), Direction::Outgoing)
        .map_err(|e| AgentError::Context(e.to_string()))?;
    let mut count = 0u32;
    for n in neighbors {
        if let Some(sid) = n.metadata.get("session_id").and_then(|v| v.as_str())
            && sid != current_session
        {
            count += 1;
        }
    }
    Ok(count)
}

/// Telemetry for supplemental graph nodes (Content/Knowledge) selected into the LLM window.
fn compute_context_stats(
    ctx_nodes: &[GraphNode],
    config: &ContextConfig,
    graph: &GraphStore,
    current_session: &str,
) -> Result<ContextStats, AgentError> {
    let mut knowledge_count = 0u32;
    let mut pinned_conventions_count = 0u32;
    let mut cross_session_links_count = 0u32;
    let mut supplemental_tokens = 0usize;

    for node in ctx_nodes {
        supplemental_tokens = supplemental_tokens.saturating_add(estimate_tokens(node));
        if matches!(node.node_type, NodeType::Knowledge(_)) {
            knowledge_count += 1;
            if node
                .metadata
                .get("pinned")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                pinned_conventions_count += 1;
            }
            cross_session_links_count = cross_session_links_count.saturating_add(
                count_cross_session_relates_to(graph, &node.id, current_session)?,
            );
        }
    }

    let max_t = config.max_tokens.max(1);
    let graph_token_percentage =
        ((supplemental_tokens as f64) / (max_t as f64) * 100.0_f64).min(100.0_f64);

    Ok(ContextStats {
        knowledge_count,
        cross_session_links_count,
        pinned_conventions_count,
        graph_token_percentage,
        repo_briefing_included: config.system_prompt.contains("## Repo Briefing"),
        compaction_triggered: false,
    })
}

/// Newest `session_summary` compaction node that summarizes any turn in the thread.
/// Incoming `Summarizes` edges are the only link, and they land on compacted turns.
pub(crate) fn latest_compaction_summary(
    graph: &GraphStore,
    full_thread: &[GraphNode],
) -> Result<Option<GraphNode>, AgentError> {
    let mut latest: Option<GraphNode> = None;
    for node in full_thread {
        let neighbors = graph
            .neighbors(&node.id, Some(EdgeType::Summarizes), Direction::Incoming)
            .map_err(|e| AgentError::Context(e.to_string()))?;
        for neighbor in neighbors {
            let NodeType::Knowledge(data) = &neighbor.node_type else {
                continue;
            };
            if neighbor.is_dismissed()
                || data.entity != "session_summary"
                || data.entity_type != "compaction"
            {
                continue;
            }
            let newer = latest
                .as_ref()
                .is_none_or(|current| neighbor.created_at > current.created_at);
            if newer {
                latest = Some(neighbor);
            }
        }
    }
    Ok(latest)
}

/// Build a relevance-scored context window from the session graph.
///
/// Algorithm:
/// 1. Find current turn (latest Interaction linked to agent)
/// 2. Walk conversation thread backward via RespondsTo edges
/// 3. Reserve the N most recent units as guaranteed, capped by `tail_max_fraction`
/// 4. Collect Content/Knowledge nodes reachable from the conversation
/// 5. Compute PageRank and BFS distances for scoring
/// 6. Score all non-guaranteed candidates
/// 7. Fit scored candidates into the remaining token budget
/// 8. Assemble ContextWindow with system prompt + selected messages
pub fn build_context(
    graph: &GraphStore,
    agent_id: &NodeId,
    config: &ContextConfig,
) -> Result<ContextWindow, AgentError> {
    build_context_with_stats(graph, agent_id, config).map(|(w, _)| w)
}

/// Same as [`build_context`], plus [`ContextStats`] for graph-context utilization telemetry.
pub fn build_context_with_stats(
    graph: &GraphStore,
    agent_id: &NodeId,
    config: &ContextConfig,
) -> Result<(ContextWindow, ContextStats), AgentError> {
    use crate::compact::is_compacted;

    if config.enable_compaction {
        tracing::debug!("enable_compaction is set — compaction handled by workflow");
    }

    let system_msg = LlmMessage::system(&config.system_prompt);
    let system_tokens = estimate_tokens_str(&config.system_prompt);

    let current_turn = match find_current_turn(graph, agent_id)? {
        Some(node) => node,
        None => {
            let stats = ContextStats {
                repo_briefing_included: config.system_prompt.contains("## Repo Briefing"),
                ..ContextStats::default()
            };
            return Ok((
                ContextWindow {
                    system: system_msg,
                    messages: vec![],
                    total_tokens: system_tokens,
                },
                stats,
            ));
        }
    };

    // Walk conversation thread (newest-first), excluding compacted nodes.
    // The summary is pinned from the full thread, including compacted turns,
    // because its Summarizes edges point at those turns.
    let full_thread = graph
        .conversation_thread(&current_turn.id)
        .map_err(|e| AgentError::Context(e.to_string()))?;
    let summary = latest_compaction_summary(graph, &full_thread)?;
    let summary_tokens = summary.as_ref().map(estimate_tokens).unwrap_or(0);
    let summary_id = summary.as_ref().map(|node| node.id.clone());
    let thread: Vec<GraphNode> = full_thread
        .into_iter()
        .filter(|n| !is_compacted(n))
        .collect();

    // Group the thread into units, then reserve the newest units that fit the tail cap.
    // `guaranteed_recent` is chronological (oldest reserved unit first).
    let chrono: Vec<GraphNode> = thread.iter().rev().cloned().collect();
    let units = group_interaction_units(&chrono);
    let in_tail = tail_unit_indexes(
        &units,
        config.guaranteed_recent_turns,
        config.max_tokens,
        config.tail_max_fraction,
    );
    let mut guaranteed_recent: Vec<GraphNode> = Vec::new();
    let mut older_conversation: Vec<GraphNode> = Vec::new();
    for (index, unit) in units.into_iter().enumerate() {
        if in_tail[index] {
            guaranteed_recent.extend(unit);
        } else {
            older_conversation.extend(unit);
        }
    }

    // The task-setting user message stays in the payload even when the scored
    // fill has no room. A later user message is kept the same way when it is
    // not already in the tail.
    let pinned_tasks = crate::compact::pinned_task_nodes(thread.iter().rev());
    let pinned_ids: HashSet<NodeId> = pinned_tasks.iter().map(|node| node.id.clone()).collect();
    let guaranteed_ids: HashSet<NodeId> = guaranteed_recent
        .iter()
        .map(|node| node.id.clone())
        .collect();
    let pinned_reserve: usize = pinned_tasks
        .iter()
        .filter(|node| !guaranteed_ids.contains(&node.id))
        .map(estimate_tokens)
        .sum();
    older_conversation.retain(|node| !pinned_ids.contains(&node.id));

    // Token accounting
    let guaranteed_tokens: usize = guaranteed_recent.iter().map(estimate_tokens).sum();
    let remaining_budget = config
        .max_tokens
        .saturating_sub(system_tokens)
        .saturating_sub(guaranteed_tokens)
        .saturating_sub(summary_tokens)
        .saturating_sub(pinned_reserve);

    // Collect Content/Knowledge nodes reachable from conversation
    let conversation_ids: Vec<NodeId> = thread.iter().map(|n| n.id.clone()).collect();
    let content_nodes = collect_context_nodes(graph, &conversation_ids)?;

    // Compute scoring inputs
    let pr_vec = graph
        .pagerank()
        .map_err(|e| AgentError::Context(e.to_string()))?;
    let pagerank_scores: HashMap<NodeId, f64> = pr_vec.into_iter().collect();

    let distances = bfs_distances(graph, &current_turn.id, BFS_MAX_DEPTH)?;

    // Score older conversation nodes
    let mut candidates: Vec<ScoredNode> = Vec::new();
    for node in &older_conversation {
        let score = score_node(node, &pagerank_scores, &distances, config, graph)?;
        candidates.push(ScoredNode {
            node: node.clone(),
            score,
            token_estimate: estimate_tokens(node),
        });
    }

    // Score content/knowledge nodes (capped by max_content_nodes)
    let mut content_scored: Vec<ScoredNode> = Vec::new();
    for node in &content_nodes {
        if summary_id.as_ref().is_some_and(|id| id == &node.id) {
            continue;
        }
        let score = score_node(node, &pagerank_scores, &distances, config, graph)?;
        content_scored.push(ScoredNode {
            node: node.clone(),
            score,
            token_estimate: estimate_tokens(node),
        });
    }
    content_scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    content_scored.truncate(config.max_content_nodes);
    candidates.extend(content_scored);

    // Fit into remaining budget
    let selected = fit_to_budget(candidates, remaining_budget);
    let selected_tokens: usize = selected.iter().map(|s| s.token_estimate).sum();

    // Assemble messages: selected (older/context) in chronological order, then guaranteed recent.
    //
    // IMPORTANT: Content and Knowledge nodes MUST NOT be interleaved between an
    // assistant message (with tool_use blocks) and the tool_result Interaction
    // nodes that follow it. Anthropic requires tool_result messages to appear
    // immediately after their corresponding tool_use message. Content nodes are
    // created during tool execution (before Interaction nodes are recorded), so
    // they have earlier created_at timestamps and sort ahead of tool results.
    //
    // Solution: partition selected into Interaction nodes (conversation) and
    // Content/Knowledge nodes (supplemental context). Place Content/Knowledge
    // nodes at the front (before the conversation begins) and sort conversation
    // nodes separately to preserve logical message ordering.
    let selected_nodes: Vec<GraphNode> = selected.into_iter().map(|s| s.node).collect();
    let (mut conv_older, mut ctx_nodes): (Vec<GraphNode>, Vec<GraphNode>) = selected_nodes
        .into_iter()
        .partition(|n| matches!(n.node_type, NodeType::Interaction(_)));

    conv_older.sort_by_key(|a| a.created_at);
    ctx_nodes.sort_by_key(|a| a.created_at);

    let stats = compute_context_stats(&ctx_nodes, config, graph, &agent_id.0)?;

    let recent_chrono = guaranteed_recent;

    // Layout: [pinned compaction summary] [task user message]
    // [content/knowledge context] [older conversation] [guaranteed recent]
    // The summary and the task message stay even when the scored fill has no room left.
    let mut all_nodes: Vec<GraphNode> = Vec::new();
    if let Some(summary) = summary {
        all_nodes.push(summary);
    }
    let present: HashSet<&NodeId> = all_nodes.iter().map(|node| &node.id).collect();
    let forced_tasks: Vec<GraphNode> = pinned_tasks
        .into_iter()
        .filter(|node| !present.contains(&node.id) && !guaranteed_ids.contains(&node.id))
        .collect();
    all_nodes.extend(forced_tasks);
    all_nodes.extend(ctx_nodes);
    all_nodes.extend(conv_older);
    all_nodes.extend(recent_chrono);

    append_pending_approval_results(&thread, &mut all_nodes);

    let all_nodes = omit_stale_pending_placeholders(&all_nodes);
    let messages = assemble_paired_messages(&all_nodes, graph, config.segment_filter.as_deref());

    let kept_ids: std::collections::HashSet<&NodeId> =
        all_nodes.iter().map(|node| &node.id).collect();
    let dropped_messages = thread
        .iter()
        .filter(|node| !kept_ids.contains(&node.id))
        .count();
    let dropped_units = count_dropped_units(&thread, &kept_ids);
    let thread_tokens: usize = thread.iter().map(estimate_tokens).sum();
    let kept_tokens =
        system_tokens + summary_tokens + guaranteed_tokens + pinned_reserve + selected_tokens;
    let dropped_tokens: usize = thread
        .iter()
        .filter(|node| !kept_ids.contains(&node.id))
        .map(estimate_tokens)
        .sum();
    tracing::info!(
        session_id = %agent_id,
        budget = config.max_tokens,
        system_tokens,
        thread_tokens,
        kept_tokens,
        dropped_tokens,
        remaining_budget,
        thread_messages = thread.len(),
        dropped_messages,
        dropped_units,
        "context selection"
    );

    let total_tokens =
        system_tokens + summary_tokens + guaranteed_tokens + pinned_reserve + selected_tokens;

    Ok((
        ContextWindow {
            system: system_msg,
            messages,
            total_tokens,
        },
        stats,
    ))
}

/// When the newest interaction is an assistant tool call with no recorded result,
/// append one tool-result node per missing id to the payload copy only.
/// A restored session otherwise drops the call, and the model never sees that
/// approval is still open. The placeholder is not stored.
fn append_pending_approval_results(thread: &[GraphNode], all_nodes: &mut Vec<GraphNode>) {
    let Some(leaf) = thread.first() else {
        return;
    };
    let NodeType::Interaction(data) = &leaf.node_type else {
        return;
    };
    if data.role != "assistant" {
        return;
    }
    let Some(calls) = leaf
        .metadata
        .get("tool_calls")
        .and_then(|value| value.as_array())
        .cloned()
    else {
        return;
    };
    let answered: std::collections::HashSet<String> = thread
        .iter()
        .filter_map(|node| {
            let NodeType::Interaction(data) = &node.node_type else {
                return None;
            };
            if data.role != "tool" {
                return None;
            }
            node.metadata
                .get("tool_call_id")
                .and_then(|value| value.as_str())
                .map(str::to_string)
        })
        .collect();

    for (offset, call) in calls.iter().enumerate() {
        let Some(id) = call.get("id").and_then(|value| value.as_str()) else {
            continue;
        };
        if id.is_empty() || answered.contains(id) {
            continue;
        }
        let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "tool".to_string(),
            content: "awaiting approval".to_string(),
            token_count: None,
        }));
        node.created_at += Duration::milliseconds(offset as i64);
        node.updated_at = node.created_at;
        node.metadata = serde_json::json!({
            "tool_call_id": id,
            "tool_name": call.get("name").and_then(|value| value.as_str()).unwrap_or(""),
            "is_error": true,
            "pending_approval": true,
        });
        all_nodes.push(node);
    }
}

/// A pending-approval placeholder shares its call id with the real result once
/// approval lands. Keep the real result and drop the placeholder so the
/// provider sees that id once.
fn omit_stale_pending_placeholders(nodes: &[GraphNode]) -> Vec<GraphNode> {
    let real_ids: std::collections::HashSet<String> = nodes
        .iter()
        .filter_map(|node| {
            if is_pending_placeholder(node) {
                return None;
            }
            tool_call_id_meta(node)
        })
        .collect();
    nodes
        .iter()
        .filter(|node| {
            if !is_pending_placeholder(node) {
                return true;
            }
            let id = tool_call_id_meta(node).unwrap_or_default();
            if real_ids.contains(&id) {
                tracing::warn!(
                    node_id = %node.id,
                    tool_call_id = %id,
                    "dropping awaiting-approval placeholder because the real result is present"
                );
                return false;
            }
            true
        })
        .cloned()
        .collect()
}

fn is_pending_placeholder(node: &GraphNode) -> bool {
    let NodeType::Interaction(data) = &node.node_type else {
        return false;
    };
    data.role == "tool"
        && node
            .metadata
            .get("pending_approval")
            .and_then(|value| value.as_bool())
            == Some(true)
}

fn tool_call_id_meta(node: &GraphNode) -> Option<String> {
    let NodeType::Interaction(data) = &node.node_type else {
        return None;
    };
    if data.role != "tool" {
        return None;
    }
    node.metadata
        .get("tool_call_id")
        .and_then(|value| value.as_str())
        .filter(|id| !id.is_empty())
        .map(str::to_string)
}

/// Convert assembled nodes, then drop tool results and tool calls that do not
/// form a contiguous run: one assistant message, then the result messages whose
/// ids equal that assistant's tool-call ids.
///
/// Each drop is logged once, with the graph node id. `LlmMessage` has no node id,
/// so this runs before the messages leave the nodes behind.
fn assemble_paired_messages(
    nodes: &[GraphNode],
    graph: &GraphStore,
    segment_filter: Option<&[String]>,
) -> Vec<LlmMessage> {
    use graphirm_llm::Role;

    let mut paired: Vec<(NodeId, LlmMessage)> = nodes
        .iter()
        .filter_map(|node| {
            node_to_message_filtered(node, graph, segment_filter)
                .map(|message| (node.id.clone(), message))
        })
        .collect();

    pull_results_ahead_of_interruptions(&mut paired);

    let mut drop_message = vec![false; paired.len()];
    let mut index = 0;
    while index < paired.len() {
        let has_calls =
            paired[index].1.role == Role::Assistant && !tool_call_ids(&paired[index].1).is_empty();
        if has_calls {
            let assistant = index;
            let run_start = index + 1;
            let mut run_end = run_start;
            while run_end < paired.len() && paired[run_end].1.role == Role::ToolResult {
                run_end += 1;
            }
            let call_ids = tool_call_ids(&paired[assistant].1);
            let matched =
                retain_matching_results(&paired, &mut drop_message, run_start, run_end, &call_ids);
            let node_id = paired[assistant].0.clone();
            drop_unmatched_tool_calls(&node_id, &mut paired[assistant].1, &matched);
            if assistant_message_empty(&paired[assistant].1) {
                tracing::warn!(
                    node_id = %node_id,
                    "dropping assistant message left empty after unpaired tool calls were removed"
                );
                drop_message[assistant] = true;
            }
            index = run_end;
            continue;
        }
        if paired[index].1.role == Role::ToolResult {
            tracing::warn!(
                node_id = %paired[index].0,
                tool_call_id = tool_result_id(&paired[index].1).unwrap_or(""),
                "dropping tool result that does not pair with a tool call"
            );
            drop_message[index] = true;
        }
        index += 1;
    }

    paired
        .into_iter()
        .enumerate()
        .filter(|(slot, _)| !drop_message[*slot])
        .map(|(_, (_, message))| message)
        .collect()
}

/// A user steer recorded between an assistant call and its results is moved
/// to after that result run, so the run stays contiguous.
fn pull_results_ahead_of_interruptions(paired: &mut Vec<(NodeId, LlmMessage)>) {
    use graphirm_llm::Role;

    let mut index = 0;
    while index < paired.len() {
        if paired[index].1.role != Role::Assistant {
            index += 1;
            continue;
        }
        let call_ids = tool_call_ids(&paired[index].1);
        if call_ids.is_empty() {
            index += 1;
            continue;
        }
        let mut cursor = index + 1;
        while cursor < paired.len() && paired[cursor].1.role == Role::ToolResult {
            cursor += 1;
        }
        let contiguous_end = cursor;
        let mut seen: std::collections::HashSet<String> = paired[index + 1..contiguous_end]
            .iter()
            .filter_map(|(_, message)| tool_result_id(message).map(str::to_string))
            .filter(|id| call_ids.contains(id))
            .collect();
        if seen.len() == call_ids.len() {
            index = contiguous_end;
            continue;
        }

        let mut pulled = Vec::new();
        let mut deferred = Vec::new();
        while cursor < paired.len() && paired[cursor].1.role != Role::Assistant {
            if paired[cursor].1.role == Role::ToolResult {
                let id = tool_result_id(&paired[cursor].1).unwrap_or("").to_string();
                if !id.is_empty() && call_ids.contains(&id) && !seen.contains(&id) {
                    seen.insert(id);
                    pulled.push(paired[cursor].clone());
                    cursor += 1;
                    if seen.len() == call_ids.len() {
                        break;
                    }
                    continue;
                }
                break;
            }
            deferred.push(paired[cursor].clone());
            cursor += 1;
        }
        if pulled.is_empty() {
            index += 1;
            continue;
        }

        let mut rebuilt = Vec::with_capacity(paired.len());
        rebuilt.extend(paired[..index + 1].iter().cloned());
        rebuilt.extend(paired[index + 1..contiguous_end].iter().cloned());
        rebuilt.extend(pulled.iter().cloned());
        rebuilt.extend(deferred);
        rebuilt.extend(paired[cursor..].iter().cloned());
        let resume = index + 1 + (contiguous_end - (index + 1)) + pulled.len();
        *paired = rebuilt;
        index = resume;
    }
}

fn tool_call_ids(message: &LlmMessage) -> std::collections::HashSet<String> {
    message
        .content
        .iter()
        .filter_map(|part| match part {
            graphirm_llm::ContentPart::ToolCall { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

fn retain_matching_results(
    paired: &[(NodeId, LlmMessage)],
    drop_message: &mut [bool],
    run_start: usize,
    run_end: usize,
    call_ids: &std::collections::HashSet<String>,
) -> std::collections::HashSet<String> {
    let mut matched = std::collections::HashSet::new();
    for slot in run_start..run_end {
        let result_id = tool_result_id(&paired[slot].1).unwrap_or("").to_string();
        if result_id.is_empty() || !call_ids.contains(&result_id) {
            tracing::warn!(
                node_id = %paired[slot].0,
                tool_call_id = %result_id,
                "dropping tool result that does not pair with a tool call"
            );
            drop_message[slot] = true;
        } else {
            matched.insert(result_id);
        }
    }
    matched
}

fn tool_result_id(message: &LlmMessage) -> Option<&str> {
    message.content.iter().find_map(|part| match part {
        graphirm_llm::ContentPart::ToolResult { id, .. } => Some(id.as_str()),
        _ => None,
    })
}

fn drop_unmatched_tool_calls(
    node_id: &NodeId,
    message: &mut LlmMessage,
    matched: &std::collections::HashSet<String>,
) {
    message.content.retain(|part| match part {
        graphirm_llm::ContentPart::ToolCall { id, .. } if !matched.contains(id) => {
            tracing::warn!(
                node_id = %node_id,
                tool_call_id = %id,
                "dropping tool call with no matching result"
            );
            false
        }
        _ => true,
    });
}

fn assistant_message_empty(message: &LlmMessage) -> bool {
    !message.content.iter().any(|part| match part {
        graphirm_llm::ContentPart::Text { text } => !text.trim().is_empty(),
        graphirm_llm::ContentPart::ToolCall { .. } => true,
        graphirm_llm::ContentPart::ToolResult { .. } => true,
    })
}

/// Build a scoped LLM message context for a subagent.
///
/// Unlike `build_context` (which reads the full conversation history from a
/// session), this builds a minimal context from:
/// 1. The agent's system prompt
/// 2. The task description (from the Task node)
/// 3. Content from explicitly referenced context nodes
///
/// This ensures subagents see only what's relevant to their task — no access
/// to the parent agent's full conversation.
pub fn build_subagent_context(
    graph: &GraphStore,
    agent_config: &crate::config::AgentConfig,
    task_id: &NodeId,
    context_node_ids: &[NodeId],
) -> Result<Vec<LlmMessage>, AgentError> {
    let mut messages = Vec::new();

    // System prompt
    messages.push(LlmMessage::system(&agent_config.system_prompt));

    // Task description
    let task_node = graph
        .get_node(task_id)
        .map_err(|e| AgentError::Context(format!("Failed to read task node: {}", e)))?;

    let task_content = match &task_node.node_type {
        NodeType::Task(data) => {
            format!("## Task: {}\n\n{}", data.title, data.description)
        }
        _ => task_node
            .metadata
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("No task description available.")
            .to_string(),
    };

    messages.push(LlmMessage::human(task_content));

    // Referenced context nodes
    for node_id in context_node_ids {
        let node = graph
            .get_node(node_id)
            .map_err(|e| AgentError::Context(format!("Failed to read context node: {}", e)))?;

        let context_text = match &node.node_type {
            NodeType::Content(data) => {
                let header = match &data.path {
                    Some(path) => format!("File: {}", path),
                    None => format!("Content ({})", data.content_type),
                };
                format!("{}\n```\n{}\n```", header, data.body)
            }
            NodeType::Knowledge(data) => {
                format!(
                    "Knowledge — {} ({}): {}",
                    data.entity, data.entity_type, data.summary
                )
            }
            NodeType::Interaction(data) => {
                format!("Previous finding: {}", data.content)
            }
            _ => serde_json::to_string_pretty(&node.node_type)
                .unwrap_or_else(|_| "Unknown context".to_string()),
        };

        messages.push(LlmMessage::human(context_text));
    }

    Ok(messages)
}

/// Select the highest-scored units that fit within a token budget.
/// A unit is one node, or one tool exchange. Score is the max of its members.
/// Cost is the sum of their token estimates. A unit is kept or dropped whole.
pub fn fit_to_budget(scored: Vec<ScoredNode>, budget: usize) -> Vec<ScoredNode> {
    let mut units = group_scored_units(&scored);
    units.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut selected = Vec::new();
    let mut remaining = budget;

    for unit in units {
        if unit.cost <= remaining {
            remaining -= unit.cost;
            for index in unit.indexes {
                selected.push(scored[index].clone());
            }
        }
    }

    selected.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    selected
}

struct ScoredUnit {
    indexes: Vec<usize>,
    score: f64,
    cost: usize,
}

fn group_scored_units(scored: &[ScoredNode]) -> Vec<ScoredUnit> {
    let mut seen = vec![false; scored.len()];
    let mut units = Vec::new();
    for (index, item) in scored.iter().enumerate() {
        let call_ids = tool_call_ids_of(&item.node);
        if call_ids.is_empty() {
            continue;
        }
        let mut indexes = vec![index];
        seen[index] = true;
        for (other_index, other) in scored.iter().enumerate() {
            if seen[other_index] {
                continue;
            }
            let Some(id) = result_call_id(&other.node) else {
                continue;
            };
            if call_ids.iter().any(|call| call == id) {
                indexes.push(other_index);
                seen[other_index] = true;
            }
        }
        let score = indexes
            .iter()
            .map(|&slot| scored[slot].score)
            .fold(f64::NEG_INFINITY, f64::max);
        let cost = indexes
            .iter()
            .map(|&slot| scored[slot].token_estimate)
            .sum();
        units.push(ScoredUnit {
            indexes,
            score,
            cost,
        });
    }
    for (index, item) in scored.iter().enumerate() {
        if seen[index] {
            continue;
        }
        units.push(ScoredUnit {
            indexes: vec![index],
            score: item.score,
            cost: item.token_estimate,
        });
    }
    units
}

/// Group a chronological interaction thread into context units.
/// Tool results are pulled onto the assistant whose call ids match, so a unit
/// never starts on a result.
pub(crate) fn group_interaction_units(chrono: &[GraphNode]) -> Vec<Vec<GraphNode>> {
    let mut claimed = vec![false; chrono.len()];
    let mut units = Vec::new();
    for index in 0..chrono.len() {
        if claimed[index] {
            continue;
        }
        let call_ids = tool_call_ids_of(&chrono[index]);
        if call_ids.is_empty() {
            claimed[index] = true;
            units.push(vec![chrono[index].clone()]);
            continue;
        }
        let mut members = vec![chrono[index].clone()];
        claimed[index] = true;
        for later in (index + 1)..chrono.len() {
            if claimed[later] {
                continue;
            }
            let Some(id) = result_call_id(&chrono[later]) else {
                continue;
            };
            if call_ids.iter().any(|call| call == id) {
                members.push(chrono[later].clone());
                claimed[later] = true;
            }
        }
        units.push(members);
    }
    units
}

/// Newest units that the tail may reserve. The newest unit is always included.
/// Further units are added while the count is under `guaranteed_recent_turns`
/// and the token sum stays within `tail_max_fraction` of `max_tokens`.
pub(crate) fn tail_unit_indexes(
    units: &[Vec<GraphNode>],
    guaranteed_recent_turns: usize,
    max_tokens: usize,
    tail_max_fraction: f64,
) -> Vec<bool> {
    let cap = (max_tokens as f64 * tail_max_fraction) as usize;
    let mut in_tail = vec![false; units.len()];
    let mut cost = 0usize;
    for (taken, index) in (0..units.len()).rev().enumerate() {
        if taken >= guaranteed_recent_turns {
            break;
        }
        let unit_cost: usize = units[index].iter().map(estimate_tokens).sum();
        if taken > 0 && cost.saturating_add(unit_cost) > cap {
            break;
        }
        in_tail[index] = true;
        cost = cost.saturating_add(unit_cost);
    }
    in_tail
}

/// Units whose members were all left out of the payload. A unit that keeps
/// any member counts as kept, so a split pair still shows up here as kept
/// and in the Phase 1 drop warning.
fn count_dropped_units(thread: &[GraphNode], kept: &std::collections::HashSet<&NodeId>) -> usize {
    let chrono: Vec<GraphNode> = thread.iter().rev().cloned().collect();
    group_interaction_units(&chrono)
        .iter()
        .filter(|unit| unit.iter().all(|node| !kept.contains(&node.id)))
        .count()
}

fn tool_call_ids_of(node: &GraphNode) -> Vec<String> {
    node.metadata
        .get("tool_calls")
        .and_then(|value| value.as_array())
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    call.get("id")
                        .and_then(|id| id.as_str())
                        .filter(|id| !id.is_empty())
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn result_call_id(node: &GraphNode) -> Option<&str> {
    let NodeType::Interaction(data) = &node.node_type else {
        return None;
    };
    if data.role != "tool" {
        return None;
    }
    node.metadata
        .get("tool_call_id")
        .and_then(|value| value.as_str())
        .filter(|id| !id.is_empty())
}

const W_RECENCY: f64 = 0.3;
const W_EDGE: f64 = 0.2;
const W_DISTANCE: f64 = 0.3;
const W_PAGERANK: f64 = 0.2;

/// Compute composite relevance score for a node.
/// Combines four signals: recency, edge type weights, graph distance, and PageRank.
/// Returns a value in approximately [0, 1].
pub fn score_node(
    node: &GraphNode,
    pagerank_scores: &HashMap<NodeId, f64>,
    distances: &HashMap<NodeId, usize>,
    config: &ContextConfig,
    graph: &GraphStore,
) -> Result<f64, AgentError> {
    let recency = score_recency(node, config.recency_decay);
    if config.recency_only {
        return Ok(W_RECENCY * recency);
    }

    let edge_raw = score_edge_weights(&node.id, graph, &config.edge_weights)?;
    let edge_normalized = edge_raw / (1.0 + edge_raw);

    let distance = score_graph_distance(&node.id, distances);

    let pagerank = pagerank_scores.get(&node.id).copied().unwrap_or(0.0);

    Ok(W_RECENCY * recency
        + W_EDGE * edge_normalized
        + W_DISTANCE * distance
        + W_PAGERANK * pagerank.min(1.0))
}

/// Compute recency score for a node using exponential decay.
/// Formula: e^(-decay * hours_since_creation)
/// Returns a value in (0, 1] where 1.0 means "just created".
pub fn score_recency(node: &GraphNode, decay: f64) -> f64 {
    let now = Utc::now();
    let elapsed = now.signed_duration_since(node.created_at);
    let hours = elapsed.num_seconds() as f64 / 3600.0;
    let hours = hours.max(0.0);
    (-decay * hours).exp()
}

/// Texts shorter than this are tokenized directly; longer ones go through the cache.
const TOKEN_CACHE_MIN_BYTES: usize = 256;
/// The cache is cleared when it grows past this many entries.
const TOKEN_CACHE_MAX_ENTRIES: usize = 100_000;

/// Load the BPE ranks now instead of on the first turn. Takes about 0.2 s in
/// a release build and about 1.3 s in a debug build.
pub fn warm_token_counter() {
    let _ = tiktoken_rs::o200k_base_singleton();
}

/// Count tokens with the o200k_base BPE.
///
/// This is a stand-in for the provider's own tokenizer (see the 2026-10-28
/// journal entry). The old estimate, words / 0.75, undercounted code by
/// about 2×. Counts for long texts are cached by content hash, since the
/// same nodes are counted on every turn.
pub fn estimate_tokens_str(text: &str) -> usize {
    use std::hash::{Hash, Hasher};
    use std::sync::{Mutex, OnceLock};

    if text.is_empty() {
        return 0;
    }
    let bpe = tiktoken_rs::o200k_base_singleton();
    if text.len() < TOKEN_CACHE_MIN_BYTES {
        return bpe.encode_ordinary(text).len();
    }

    static CACHE: OnceLock<Mutex<HashMap<u64, usize>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let key = hasher.finish();
    if let Some(count) = cache.lock().ok().and_then(|map| map.get(&key).copied()) {
        return count;
    }
    let count = bpe.encode_ordinary(text).len();
    if let Ok(mut map) = cache.lock() {
        if map.len() >= TOKEN_CACHE_MAX_ENTRIES {
            map.clear();
        }
        map.insert(key, count);
    }
    count
}

/// Estimate token count for a GraphNode from the text the window would send.
pub fn estimate_tokens(node: &GraphNode) -> usize {
    estimate_tokens_str(&window_text(node))
}

/// Tool outputs and Content bodies longer than this are cut to a head and a
/// tail when sent to the model. The graph keeps the full text.
pub const WINDOW_OUTPUT_MAX_BYTES: usize = 20_000;

/// The text a node contributes to the context window. Tool results and
/// Content bodies go through [`cap_window_text`]; everything else is sent as
/// stored.
pub fn window_text(node: &GraphNode) -> std::borrow::Cow<'_, str> {
    match &node.node_type {
        NodeType::Interaction(data) if data.role == "tool" => cap_window_text(&data.content),
        NodeType::Content(data) => cap_window_text(&data.body),
        _ => std::borrow::Cow::Borrowed(get_text_content(node)),
    }
}

/// Keep the first and last half of [`WINDOW_OUTPUT_MAX_BYTES`], cut at line
/// breaks where possible, with a notice in between saying how much was left out.
pub fn cap_window_text(text: &str) -> std::borrow::Cow<'_, str> {
    if text.len() <= WINDOW_OUTPUT_MAX_BYTES {
        return std::borrow::Cow::Borrowed(text);
    }
    let half = WINDOW_OUTPUT_MAX_BYTES / 2;
    // Snap to a line break only when one is this close to the cut, so a text
    // with few newlines does not lose most of its head or tail.
    let snap = half / 5;

    let mut head_end = half;
    while !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut snap_start = head_end - snap;
    while !text.is_char_boundary(snap_start) {
        snap_start += 1;
    }
    if let Some(newline) = text[snap_start..head_end].rfind('\n') {
        head_end = snap_start + newline + 1;
    }

    let mut tail_start = text.len() - half;
    while !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let mut snap_end = (tail_start + snap).min(text.len());
    while !text.is_char_boundary(snap_end) {
        snap_end -= 1;
    }
    if let Some(newline) = text[tail_start..snap_end].find('\n') {
        tail_start += newline + 1;
    }

    let head = &text[..head_end];
    let omitted = &text[head_end..tail_start];
    std::borrow::Cow::Owned(format!(
        "{}{}[... {} bytes ({} lines) omitted from this view. The full output is stored \
         in the graph; narrow the command, or read with offset/limit.]\n{}",
        head,
        if head.ends_with('\n') { "" } else { "\n" },
        omitted.len(),
        omitted.matches('\n').count(),
        &text[tail_start..]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    #[test]
    fn test_build_subagent_context_basic() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let config = crate::config::AgentConfig {
            system_prompt: "You are an exploration agent.".to_string(),
            ..crate::config::AgentConfig::default()
        };

        let task_node = GraphNode::new(NodeType::Task(TaskData {
            title: "Analyze auth module".to_string(),
            description: "Read all files in src/auth/ and summarize patterns.".to_string(),
            status: graphirm_graph::nodes::TaskStatus::Pending,
            priority: Some(1),
        }));
        let task_id = task_node.id.clone();
        graph.add_node(task_node).unwrap();

        let context = build_subagent_context(&graph, &config, &task_id, &[]).unwrap();

        // System prompt + task description = 2 messages
        assert_eq!(context.len(), 2);
        assert_eq!(context[0].role, graphirm_llm::Role::System);
        assert_eq!(context[1].role, graphirm_llm::Role::Human);
        let task_text: String = context[1]
            .content
            .iter()
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert!(task_text.contains("Analyze auth module"));
        assert!(task_text.contains("summarize patterns"));
    }

    #[test]
    fn test_build_subagent_context_with_referenced_nodes() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let config = crate::config::AgentConfig::default();

        let task_node = GraphNode::new(NodeType::Task(TaskData {
            title: "Review code".to_string(),
            description: "Review the auth module.".to_string(),
            status: graphirm_graph::nodes::TaskStatus::Pending,
            priority: None,
        }));
        let task_id = task_node.id.clone();
        graph.add_node(task_node).unwrap();

        let content1 = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("src/auth/mod.rs".to_string()),
            body: "pub mod login;\npub mod session;".to_string(),
            language: Some("rust".to_string()),
        }));
        let c1_id = content1.id.clone();
        graph.add_node(content1).unwrap();

        let knowledge1 = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "auth patterns".to_string(),
            entity_type: "concept".to_string(),
            summary: "Uses JWT with refresh tokens".to_string(),
            confidence: 0.9,
        }));
        let k1_id = knowledge1.id.clone();
        graph.add_node(knowledge1).unwrap();

        let context = build_subagent_context(&graph, &config, &task_id, &[c1_id, k1_id]).unwrap();

        // System + task + 2 context nodes = 4
        assert_eq!(context.len(), 4);
        let msg2_text: String = context[2]
            .content
            .iter()
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        let msg3_text: String = context[3]
            .content
            .iter()
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert!(msg2_text.contains("src/auth/mod.rs"));
        assert!(msg3_text.contains("JWT with refresh tokens"));
    }

    #[test]
    fn test_build_subagent_context_empty_context_nodes() {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let config = crate::config::AgentConfig::default();

        let task_node = GraphNode::new(NodeType::Task(TaskData {
            title: "Simple task".to_string(),
            description: "Do something simple.".to_string(),
            status: graphirm_graph::nodes::TaskStatus::Pending,
            priority: None,
        }));
        let task_id = task_node.id.clone();
        graph.add_node(task_node).unwrap();

        let context = build_subagent_context(&graph, &config, &task_id, &[]).unwrap();
        assert_eq!(context.len(), 2); // system + task only
    }

    #[test]
    fn context_config_default_values() {
        let config = ContextConfig::default();
        assert_eq!(config.max_tokens, 128_000);
        assert_eq!(config.guaranteed_recent_turns, 4);
        assert!((config.tail_max_fraction - 0.5).abs() < f64::EPSILON);
        assert_eq!(config.max_content_nodes, 20);
        assert!((config.recency_decay - 0.1).abs() < f64::EPSILON);
        assert!(!config.enable_compaction);
    }

    #[test]
    fn edge_weights_default_values() {
        let w = EdgeWeights::default();
        assert!((w.modifies - 1.0).abs() < f64::EPSILON);
        assert!((w.produces - 0.8).abs() < f64::EPSILON);
        assert!((w.reads - 0.6).abs() < f64::EPSILON);
        assert!((w.relates_to - 0.4).abs() < f64::EPSILON);
        assert!((w.responds_to - 0.3).abs() < f64::EPSILON);
        assert!((w.other - 0.1).abs() < f64::EPSILON);
    }

    #[test]
    fn context_config_from_toml() {
        let toml_str = r#"
            max_tokens = 64000
            system_prompt = "You are a Rust expert."
            guaranteed_recent_turns = 6
            max_content_nodes = 10
            recency_decay = 0.05
            enable_compaction = true

            [edge_weights]
            modifies = 2.0
            produces = 1.5
            reads = 1.0
            relates_to = 0.5
            responds_to = 0.2
            other = 0.05
        "#;
        let config: ContextConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.max_tokens, 64_000);
        assert_eq!(config.system_prompt, "You are a Rust expert.");
        assert_eq!(config.guaranteed_recent_turns, 6);
        assert!((config.tail_max_fraction - 0.5).abs() < f64::EPSILON);
        assert_eq!(config.max_content_nodes, 10);
        assert!((config.recency_decay - 0.05).abs() < f64::EPSILON);
        assert!(config.enable_compaction);
        assert!((config.edge_weights.modifies - 2.0).abs() < f64::EPSILON);
        assert!((config.edge_weights.produces - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn context_config_from_toml_with_defaults() {
        let toml_str = r#"
            max_tokens = 32000
        "#;
        let config: ContextConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.max_tokens, 32_000);
        assert_eq!(config.guaranteed_recent_turns, 4);
        assert!((config.edge_weights.modifies - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn scored_node_construction() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hello world".to_string(),
            token_count: None,
        }));
        let scored = ScoredNode {
            node: node.clone(),
            score: 0.85,
            token_estimate: 4,
        };
        assert!((scored.score - 0.85).abs() < f64::EPSILON);
        assert_eq!(scored.token_estimate, 4);
        assert_eq!(scored.node.id, node.id);
    }

    #[test]
    fn context_window_construction() {
        let window = ContextWindow {
            system: LlmMessage::system("You are helpful."),
            messages: vec![LlmMessage::human("Hi"), LlmMessage::assistant("Hello!")],
            total_tokens: 100,
        };
        assert_eq!(window.messages.len(), 2);
        assert_eq!(window.total_tokens, 100);
    }

    #[test]
    fn get_text_content_interaction() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "What is Rust?".to_string(),
            token_count: None,
        }));
        assert_eq!(get_text_content(&node), "What is Rust?");
    }

    #[test]
    fn get_text_content_content_node() {
        let node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("main.rs".to_string()),
            body: "fn main() {}".to_string(),
            language: Some("rust".to_string()),
        }));
        assert_eq!(get_text_content(&node), "fn main() {}");
    }

    #[test]
    fn get_text_content_knowledge_node() {
        let node = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "GraphStore".to_string(),
            entity_type: "struct".to_string(),
            summary: "Dual-write graph persistence.".to_string(),
            confidence: 0.9,
        }));
        assert_eq!(get_text_content(&node), "Dual-write graph persistence.");
    }

    #[test]
    fn node_to_message_user() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hello!".to_string(),
            token_count: None,
        }));
        let msg = node_to_message(&node).unwrap();
        assert_eq!(msg.role, graphirm_llm::Role::Human);
    }

    #[test]
    fn node_to_message_assistant() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "Hi there!".to_string(),
            token_count: None,
        }));
        let msg = node_to_message(&node).unwrap();
        assert_eq!(msg.role, graphirm_llm::Role::Assistant);
    }

    #[test]
    fn node_to_message_content() {
        let node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("lib.rs".to_string()),
            body: "pub mod graph;".to_string(),
            language: Some("rust".to_string()),
        }));
        let msg = node_to_message(&node).unwrap();
        assert_eq!(msg.role, graphirm_llm::Role::Human);
    }

    #[test]
    fn node_to_message_task_returns_none() {
        let node = GraphNode::new(NodeType::Task(TaskData {
            title: "Fix bug".to_string(),
            description: "Something is broken".to_string(),
            status: graphirm_graph::nodes::TaskStatus::Pending,
            priority: Some(1),
        }));
        assert!(node_to_message(&node).is_none());
    }

    #[test]
    fn estimate_tokens_str_known_strings() {
        // o200k_base: each common English word is one token.
        assert_eq!(estimate_tokens_str("Hello world"), 2);
        assert_eq!(estimate_tokens_str(""), 0);
        assert_eq!(
            estimate_tokens_str("one two three four five six seven eight nine ten"),
            10
        );
        assert_eq!(estimate_tokens_str("hello"), 1);
    }

    #[test]
    fn estimate_tokens_str_counts_code_well_above_the_word_estimate() {
        let code = "fn main() {\n    let x: Vec<u8> = vec![1, 2, 3];\n    \
                    println!(\"{:?}\", x.iter().map(|b| b * 2).collect::<Vec<_>>());\n}\n";
        let words = code.split_whitespace().count();
        let old_estimate = (words as f64 / 0.75).ceil() as usize;
        assert!(
            estimate_tokens_str(code) * 2 >= old_estimate * 3,
            "code count {} should be at least 1.5x the word estimate {}",
            estimate_tokens_str(code),
            old_estimate
        );
    }

    #[test]
    fn estimate_tokens_str_cached_count_matches_direct_count() {
        let long = "let value = compute(input);\n".repeat(40);
        assert!(long.len() >= TOKEN_CACHE_MIN_BYTES);
        let direct = tiktoken_rs::o200k_base_singleton()
            .encode_ordinary(&long)
            .len();
        assert_eq!(estimate_tokens_str(&long), direct);
        assert_eq!(estimate_tokens_str(&long), direct);
    }

    #[test]
    fn estimate_tokens_node() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "What is the meaning of life the universe and everything".to_string(),
            token_count: None,
        }));
        assert_eq!(estimate_tokens(&node), 10);
    }

    fn tool_node(content: String) -> GraphNode {
        let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "tool".to_string(),
            content,
            token_count: None,
        }));
        node.metadata = serde_json::json!({ "tool_call_id": "call_1" });
        node
    }

    /// Notice length plus the two halves, with room for the line-break snap.
    fn capped_limit() -> usize {
        WINDOW_OUTPUT_MAX_BYTES + 200
    }

    #[test]
    fn cap_window_text_leaves_text_at_the_limit_unchanged() {
        let text = "a".repeat(WINDOW_OUTPUT_MAX_BYTES);
        assert!(matches!(
            cap_window_text(&text),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn cap_window_text_keeps_head_and_tail_of_a_large_output() {
        let lines: Vec<String> = (0..50_000).map(|i| format!("line {i}")).collect();
        let text = lines.join("\n") + "\n";
        let capped = cap_window_text(&text);
        assert!(capped.len() <= capped_limit(), "len {}", capped.len());
        assert!(capped.starts_with("line 0\n"));
        assert!(capped.ends_with("line 49999\n"));
        assert!(capped.contains("omitted from this view"));

        let notice_start = capped.find("[... ").unwrap();
        assert!(capped[..notice_start].ends_with('\n'));
        let notice = &capped[notice_start..];
        let open = notice.find('(').unwrap();
        let omitted_lines: usize = notice[open + 1..]
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let kept_lines = capped.lines().count() - 1;
        assert_eq!(kept_lines + omitted_lines, 50_000);
    }

    #[test]
    fn cap_window_text_does_not_split_multibyte_characters() {
        // 3-byte characters and no newlines, so every cut lands on a raw offset.
        let text = "€".repeat(WINDOW_OUTPUT_MAX_BYTES);
        let capped = cap_window_text(&text);
        assert!(capped.len() <= capped_limit());
        assert!(capped.starts_with('€') && capped.ends_with('€'));
    }

    #[test]
    fn cap_window_text_keeps_most_of_the_head_when_newlines_are_rare() {
        let text = format!("x\n{}", "y".repeat(100_000));
        let capped = cap_window_text(&text);
        let head = &capped[..capped.find("[... ").unwrap()];
        assert!(
            head.len() > WINDOW_OUTPUT_MAX_BYTES / 2 - 10,
            "head {}",
            head.len()
        );
    }

    #[test]
    fn node_to_message_caps_tool_output_and_leaves_the_node_whole() {
        let big = "match: src/lib.rs\n".repeat(300_000);
        let node = tool_node(big.clone());
        let message = node_to_message(&node).unwrap();
        let sent: usize = message
            .content
            .iter()
            .map(|part| match part {
                graphirm_llm::ContentPart::ToolResult { content, .. } => content.len(),
                _ => 0,
            })
            .sum();
        assert!(sent > 0 && sent < capped_limit() + 20, "sent {sent}");
        match &node.node_type {
            NodeType::Interaction(data) => assert_eq!(data.content, big),
            _ => unreachable!(),
        }
    }

    #[test]
    fn node_to_message_caps_content_bodies() {
        let node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "command_output".to_string(),
            path: None,
            body: "z".repeat(1_000_000),
            language: None,
        }));
        let message = node_to_message(&node).unwrap();
        let sent: usize = message
            .content
            .iter()
            .map(|part| serde_json::to_string(part).unwrap().len())
            .sum();
        assert!(sent < capped_limit() + 200, "sent {sent}");
    }

    #[test]
    fn estimate_tokens_counts_the_capped_text() {
        let node = tool_node("word ".repeat(1_000_000));
        assert!(estimate_tokens(&node) < WINDOW_OUTPUT_MAX_BYTES / 2);
    }

    #[test]
    fn build_context_from_session() {
        let graph = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test-agent".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("You are helpful.".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut prev_id: Option<NodeId> = None;
        for i in 0..20 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content: format!("Message {i}"),
                token_count: None,
            }));
            node.created_at = Utc::now() - Duration::hours(20 - i as i64);
            node.updated_at = node.created_at;
            let node_id = node.id.clone();
            graph.add_node(node).unwrap();

            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    node_id.clone(),
                ))
                .unwrap();

            if let Some(pid) = &prev_id {
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::RespondsTo,
                        node_id.clone(),
                        pid.clone(),
                    ))
                    .unwrap();
            }
            prev_id = Some(node_id);
        }

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "You are helpful.".to_string(),
            guaranteed_recent_turns: 4,
            recency_decay: 0.1,
            enable_compaction: false,
            ..ContextConfig::default()
        };

        let window = build_context(&graph, &agent_id, &config).unwrap();

        assert_eq!(window.system.role, graphirm_llm::Role::System);
        assert!(
            window.messages.len() >= 4,
            "Should include at least 4 guaranteed recent turns, got {}",
            window.messages.len()
        );
        assert!(
            window.total_tokens <= config.max_tokens,
            "Total tokens {} should fit in budget {}",
            window.total_tokens,
            config.max_tokens
        );

        let last_msg = window.messages.last().unwrap();
        let last_content = &last_msg.content;
        let has_msg_19 = last_content.iter().any(|part| {
            matches!(part, graphirm_llm::ContentPart::Text { text } if text.contains("Message 19"))
        });
        assert!(has_msg_19, "Last message should contain 'Message 19'");
    }

    /// T1. The reserved tail starts on a tool result whose call sits just
    /// outside the tail and does not fit the remaining budget.
    #[test]
    fn t1_tail_boundary_drops_orphaned_tool_result() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let call_body = "word ".repeat(400);
        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            ("user", "ask read".to_string(), serde_json::json!({})),
            (
                "assistant",
                call_body,
                serde_json::json!({"tool_calls": [{"id": "call_1", "name": "read", "arguments": {}}]}),
            ),
            (
                "tool",
                "result body".to_string(),
                serde_json::json!({"tool_call_id": "call_1"}),
            ),
            ("assistant", "tail a".to_string(), serde_json::json!({})),
            ("user", "tail b".to_string(), serde_json::json!({})),
            ("assistant", "tail c".to_string(), serde_json::json!({})),
        ];

        let mut prev_id: Option<NodeId> = None;
        for (i, (role, content, metadata)) in nodes.into_iter().enumerate() {
            let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content,
                token_count: None,
            }));
            node.metadata = metadata;
            node.created_at = Utc::now() - Duration::minutes((10 - i) as i64);
            node.updated_at = node.created_at;
            let node_id = node.id.clone();
            graph.add_node(node).unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    node_id.clone(),
                ))
                .unwrap();
            if let Some(pid) = &prev_id {
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::RespondsTo,
                        node_id.clone(),
                        pid.clone(),
                    ))
                    .unwrap();
            }
            prev_id = Some(node_id);
        }

        let config = ContextConfig {
            max_tokens: 40,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
    }

    /// T2. A tool result with an empty id is not sent.
    #[test]
    fn t2_empty_tool_call_id_is_dropped() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            (
                "assistant",
                "calling".to_string(),
                serde_json::json!({"tool_calls": [{"id": "call_1", "name": "read", "arguments": {}}]}),
            ),
            (
                "tool",
                "result body".to_string(),
                serde_json::json!({"tool_call_id": ""}),
            ),
            ("user", "tail b".to_string(), serde_json::json!({})),
            ("assistant", "tail c".to_string(), serde_json::json!({})),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        let has_empty_result = window.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(part, graphirm_llm::ContentPart::ToolResult { id, .. } if id.is_empty())
            })
        });
        assert!(
            !has_empty_result,
            "empty tool_call_id result must be dropped"
        );
        assert_tool_pairing(&window.messages);
    }

    /// T3. An older tool call that fits, whose result does not, leaves no unmatched call.
    #[test]
    fn t3_kept_call_with_dropped_result_has_no_unmatched_tool_use() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let result_body = "word ".repeat(400);
        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            ("user", "go".to_string(), serde_json::json!({})),
            (
                "assistant",
                "see file".to_string(),
                serde_json::json!({"tool_calls": [{"id": "call_1", "name": "read", "arguments": {}}]}),
            ),
            (
                "tool",
                result_body,
                serde_json::json!({"tool_call_id": "call_1"}),
            ),
            ("user", "n1".to_string(), serde_json::json!({})),
            ("assistant", "n2".to_string(), serde_json::json!({})),
            ("user", "n3".to_string(), serde_json::json!({})),
            ("assistant", "n4".to_string(), serde_json::json!({})),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 40,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
    }

    /// T4. T1's chain under unit grouping. The exchange is fully in or fully
    /// out, and the tail does not reserve a result that pairing then drops.
    #[test]
    fn t4_exchange_is_atomic_when_tail_would_start_on_a_result() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let call_body = "word ".repeat(400);
        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            ("user", "ask read".to_string(), serde_json::json!({})),
            (
                "assistant",
                call_body,
                serde_json::json!({"tool_calls": [{"id": "call_1", "name": "read", "arguments": {}}]}),
            ),
            (
                "tool",
                "result body".to_string(),
                serde_json::json!({"tool_call_id": "call_1"}),
            ),
            ("assistant", "tail a".to_string(), serde_json::json!({})),
            ("user", "tail b".to_string(), serde_json::json!({})),
            ("assistant", "tail c".to_string(), serde_json::json!({})),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 40,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);

        let call_present = window.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(part, graphirm_llm::ContentPart::ToolCall { id, .. } if id == "call_1")
            })
        });
        let result_present = window.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(part, graphirm_llm::ContentPart::ToolResult { id, .. } if id == "call_1")
            })
        });
        assert_eq!(
            call_present, result_present,
            "tool exchange must be fully in or fully out"
        );
        assert_eq!(
            window.total_tokens,
            visible_token_estimate(&window),
            "tail reserved a node that pairing then dropped"
        );
    }

    /// T5. Three parallel results stay with the assistant that called them,
    /// including when the exchange is larger than the knapsack budget.
    #[test]
    fn t5_parallel_results_stay_with_their_call() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            (
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [
                        {"id": "call_1", "name": "read", "arguments": {}},
                        {"id": "call_2", "name": "read", "arguments": {}},
                        {"id": "call_3", "name": "read", "arguments": {}}
                    ]
                }),
            ),
            (
                "tool",
                "one".to_string(),
                serde_json::json!({"tool_call_id": "call_1"}),
            ),
            (
                "tool",
                "word ".repeat(400),
                serde_json::json!({"tool_call_id": "call_2"}),
            ),
            (
                "tool",
                "three".to_string(),
                serde_json::json!({"tool_call_id": "call_3"}),
            ),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 40,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
        let result_ids: Vec<&str> = window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::ToolResult { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(result_ids, ["call_1", "call_2", "call_3"]);
    }

    /// T6. Four huge tail units leave at least half the budget for everything
    /// else. The newest unit is kept whole when it still fits the budget.
    #[test]
    fn t6_tail_fraction_leaves_half_the_budget() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let huge = |label: &str| format!("{label} {}", "word ".repeat(299));
        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            (
                "user",
                "marker-node word ".repeat(25).to_string(),
                serde_json::json!({}),
            ),
            ("user", huge("huge-one"), serde_json::json!({})),
            ("user", huge("huge-two"), serde_json::json!({})),
            ("user", huge("huge-three"), serde_json::json!({})),
            ("user", huge("huge-four"), serde_json::json!({})),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 1000,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        let text = message_text(&window);
        assert!(text.contains("huge-four"), "newest unit stays in the tail");
        assert!(
            text.contains("marker-node"),
            "at least half the budget must remain for the rest"
        );
        let huge_kept = ["huge-one", "huge-two", "huge-three", "huge-four"]
            .iter()
            .filter(|label| text.contains(*label))
            .count();
        assert!(
            huge_kept < 4,
            "tail took every huge unit and left nothing for the rest, kept {huge_kept}"
        );
    }

    /// An intact parallel run stays together. A check that only looks at the
    /// message directly before each result would drop the second and third.
    #[test]
    fn intact_parallel_run_keeps_every_result_with_its_call() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let nodes: Vec<(&str, String, serde_json::Value)> = vec![
            (
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [
                        {"id": "call_1", "name": "read", "arguments": {}},
                        {"id": "call_2", "name": "read", "arguments": {}},
                        {"id": "call_3", "name": "read", "arguments": {}}
                    ]
                }),
            ),
            (
                "tool",
                "one".to_string(),
                serde_json::json!({"tool_call_id": "call_1"}),
            ),
            (
                "tool",
                "two".to_string(),
                serde_json::json!({"tool_call_id": "call_2"}),
            ),
            (
                "tool",
                "three".to_string(),
                serde_json::json!({"tool_call_id": "call_3"}),
            ),
        ];
        link_chain(&graph, &agent_id, nodes);

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
        let result_ids: Vec<&str> = window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::ToolResult { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(result_ids, ["call_1", "call_2", "call_3"]);
    }

    #[test]
    fn pending_approval_records_a_tool_result() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();
        link_chain(
            &graph,
            &agent_id,
            vec![(
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [{"id": "call_1", "name": "bash", "arguments": {}}]
                }),
            )],
        );

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
        assert!(window.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    graphirm_llm::ContentPart::ToolResult { id, content, .. }
                        if id == "call_1" && content == "awaiting approval"
                )
            })
        }));

        let again = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&again.messages);
        assert!(again.messages.iter().any(|message| {
            message.content.iter().any(|part| {
                matches!(
                    part,
                    graphirm_llm::ContentPart::ToolResult { id, content, .. }
                        if id == "call_1" && content == "awaiting approval"
                )
            })
        }));
        assert_eq!(
            pending_approval_count(&graph, &agent_id, "call_1"),
            0,
            "awaiting approval stays in the payload copy and is not stored"
        );
    }

    #[test]
    fn pending_call_that_is_later_approved_sends_the_real_result_once() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();
        link_chain(
            &graph,
            &agent_id,
            vec![(
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [{"id": "call_1", "name": "read", "arguments": {"path": "/tmp/notes.txt"}}]
                }),
            )],
        );
        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let pending = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&pending.messages);
        assert_eq!(tool_result_contents(&pending), vec!["awaiting approval"]);
        assert_eq!(pending_approval_count(&graph, &agent_id, "call_1"), 0);

        let assistant_id = graph
            .neighbors(&agent_id, Some(EdgeType::Produces), Direction::Outgoing)
            .unwrap()
            .into_iter()
            .find(|node| {
                matches!(&node.node_type, NodeType::Interaction(data) if data.role == "assistant")
            })
            .unwrap()
            .id;
        let mut result = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "tool".to_string(),
            content: "file body".to_string(),
            token_count: None,
        }));
        result.metadata = serde_json::json!({
            "tool_call_id": "call_1",
            "tool_name": "read"
        });
        let result_id = result.id.clone();
        graph.add_node(result).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                result_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                result_id,
                assistant_id,
            ))
            .unwrap();

        let approved = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&approved.messages);
        assert_eq!(tool_result_contents(&approved), vec!["file body"]);
        assert_eq!(pending_approval_count(&graph, &agent_id, "call_1"), 0);
    }

    fn pending_approval_count(graph: &GraphStore, agent_id: &NodeId, call_id: &str) -> usize {
        graph
            .neighbors(agent_id, Some(EdgeType::Produces), Direction::Outgoing)
            .unwrap()
            .into_iter()
            .filter(|node| {
                node.metadata
                    .get("tool_call_id")
                    .and_then(|value| value.as_str())
                    == Some(call_id)
                    && node
                        .metadata
                        .get("pending_approval")
                        .and_then(|value| value.as_bool())
                        == Some(true)
            })
            .count()
    }

    fn tool_result_contents(window: &ContextWindow) -> Vec<&str> {
        window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn pending_placeholder_is_dropped_when_the_real_result_arrives() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();
        link_chain(
            &graph,
            &agent_id,
            vec![
                ("user", "Read the notes".to_string(), serde_json::json!({})),
                (
                    "assistant",
                    "calling".to_string(),
                    serde_json::json!({
                        "tool_calls": [{"id": "call_1", "name": "read", "arguments": {"path": "/tmp/notes.txt"}}]
                    }),
                ),
                (
                    "tool",
                    "awaiting approval".to_string(),
                    serde_json::json!({
                        "tool_call_id": "call_1",
                        "tool_name": "read",
                        "is_error": true,
                        "pending_approval": true
                    }),
                ),
                (
                    "tool",
                    "file body".to_string(),
                    serde_json::json!({
                        "tool_call_id": "call_1",
                        "tool_name": "read"
                    }),
                ),
            ],
        );

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
        let results: Vec<&str> = window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::ToolResult { id, content, .. } if id == "call_1" => {
                    Some(content.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(results, ["file body"]);
    }

    #[test]
    fn assembled_payloads_are_the_provider_body() {
        let rejected = provider_body(&rejected_call_window());
        let approved = provider_body(&pending_then_approved_window());
        assert_eq!(
            tool_result_bodies(&rejected),
            vec![(
                "call_rejected".to_string(),
                "rejected by user: no bash".to_string()
            )]
        );
        assert_eq!(
            tool_result_bodies(&approved),
            vec![("call_1".to_string(), "file body".to_string())]
        );
        if let Ok(dir) = std::env::var("GRAPHIRM_DUMP_TOOL_PAYLOADS") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                format!("{dir}/rejected.json"),
                serde_json::to_vec_pretty(&rejected).unwrap(),
            )
            .unwrap();
            std::fs::write(
                format!("{dir}/pending-then-approved.json"),
                serde_json::to_vec_pretty(&approved).unwrap(),
            )
            .unwrap();
        }
    }

    fn rejected_call_window() -> ContextWindow {
        scenario_window(vec![
            (
                "user",
                "Read /tmp/notes.txt".to_string(),
                serde_json::json!({}),
            ),
            (
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [{"id": "call_rejected", "name": "read", "arguments": {"path": "/tmp/secret.txt"}}]
                }),
            ),
            (
                "tool",
                "rejected by user: no bash".to_string(),
                serde_json::json!({
                    "tool_call_id": "call_rejected",
                    "tool_name": "read",
                    "is_error": true
                }),
            ),
        ])
    }

    fn pending_then_approved_window() -> ContextWindow {
        scenario_window(vec![
            (
                "user",
                "Read /tmp/notes.txt".to_string(),
                serde_json::json!({}),
            ),
            (
                "assistant",
                "calling".to_string(),
                serde_json::json!({
                    "tool_calls": [{"id": "call_1", "name": "read", "arguments": {"path": "/tmp/notes.txt"}}]
                }),
            ),
            (
                "tool",
                "awaiting approval".to_string(),
                serde_json::json!({
                    "tool_call_id": "call_1",
                    "tool_name": "read",
                    "is_error": true,
                    "pending_approval": true
                }),
            ),
            (
                "tool",
                "file body".to_string(),
                serde_json::json!({
                    "tool_call_id": "call_1",
                    "tool_name": "read"
                }),
            ),
        ])
    }

    fn scenario_window(nodes: Vec<(&str, String, serde_json::Value)>) -> ContextWindow {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();
        link_chain(&graph, &agent_id, nodes);
        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        build_context(&graph, &agent_id, &config).unwrap()
    }

    fn provider_body(window: &ContextWindow) -> serde_json::Value {
        let mut messages = vec![window.system.clone()];
        messages.extend(window.messages.iter().cloned());
        let tool = graphirm_llm::ToolDefinition::new(
            "read",
            "Read a UTF-8 text file by path.",
            serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        );
        let config = graphirm_llm::CompletionConfig::new("unset")
            .with_max_tokens(128)
            .with_temperature(0.0);
        graphirm_llm::openrouter::build_openai_body(&messages, &[tool], &config)
    }

    fn tool_result_bodies(body: &serde_json::Value) -> Vec<(String, String)> {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "tool")
            .map(|message| {
                (
                    message["tool_call_id"].as_str().unwrap_or("").to_string(),
                    message["content"].as_str().unwrap_or("").to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn steer_between_call_and_result_is_placed_after_the_run() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("S".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();
        link_chain(
            &graph,
            &agent_id,
            vec![
                (
                    "assistant",
                    "calling".to_string(),
                    serde_json::json!({
                        "tool_calls": [{"id": "call_1", "name": "read", "arguments": {}}]
                    }),
                ),
                ("user", "steer this".to_string(), serde_json::json!({})),
                (
                    "tool",
                    "file body".to_string(),
                    serde_json::json!({"tool_call_id": "call_1"}),
                ),
            ],
        );

        let config = ContextConfig {
            max_tokens: 500,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 4,
            ..ContextConfig::default()
        };
        let window = build_context(&graph, &agent_id, &config).unwrap();
        assert_tool_pairing(&window.messages);
        let sketch: Vec<String> = window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .map(|part| match part {
                graphirm_llm::ContentPart::ToolCall { id, .. } => format!("call:{id}"),
                graphirm_llm::ContentPart::ToolResult { id, .. } => format!("result:{id}"),
                graphirm_llm::ContentPart::Text { text } => text.clone(),
            })
            .collect();
        assert_eq!(
            sketch,
            vec![
                "calling".to_string(),
                "call:call_1".to_string(),
                "result:call_1".to_string(),
                "steer this".to_string(),
            ]
        );
    }

    fn message_text(window: &ContextWindow) -> String {
        window
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                graphirm_llm::ContentPart::ToolResult { content, .. } => Some(content.as_str()),
                graphirm_llm::ContentPart::ToolCall { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn visible_token_estimate(window: &ContextWindow) -> usize {
        let system_text = window
            .system
            .content
            .iter()
            .filter_map(|part| match part {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        let mut tokens = estimate_tokens_str(&system_text);
        for message in &window.messages {
            for part in &message.content {
                match part {
                    graphirm_llm::ContentPart::Text { text }
                    | graphirm_llm::ContentPart::ToolResult { content: text, .. } => {
                        tokens += estimate_tokens_str(text);
                    }
                    graphirm_llm::ContentPart::ToolCall { .. } => {}
                }
            }
        }
        tokens
    }

    fn link_chain(
        graph: &GraphStore,
        agent_id: &NodeId,
        nodes: Vec<(&str, String, serde_json::Value)>,
    ) {
        let mut prev_id: Option<NodeId> = None;
        for (i, (role, content, metadata)) in nodes.into_iter().enumerate() {
            let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content,
                token_count: None,
            }));
            node.metadata = metadata;
            node.created_at = Utc::now() - Duration::minutes((20 - i) as i64);
            node.updated_at = node.created_at;
            let node_id = node.id.clone();
            graph.add_node(node).unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    node_id.clone(),
                ))
                .unwrap();
            if let Some(pid) = &prev_id {
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::RespondsTo,
                        node_id.clone(),
                        pid.clone(),
                    ))
                    .unwrap();
            }
            prev_id = Some(node_id);
        }
    }

    fn assert_tool_pairing(messages: &[graphirm_llm::LlmMessage]) {
        use graphirm_llm::{ContentPart, Role};

        let mut i = 0;
        while i < messages.len() {
            if messages[i].role == Role::ToolResult {
                panic!("tool result at message {i} does not follow its assistant call");
            }
            if messages[i].role != Role::Assistant {
                i += 1;
                continue;
            }
            let call_ids: Vec<&str> = messages[i]
                .content
                .iter()
                .filter_map(|part| match part {
                    ContentPart::ToolCall { id, .. } => Some(id.as_str()),
                    _ => None,
                })
                .collect();
            if call_ids.is_empty() {
                i += 1;
                continue;
            }
            let mut result_ids: Vec<&str> = Vec::new();
            let mut j = i + 1;
            while j < messages.len() && messages[j].role == Role::ToolResult {
                for part in &messages[j].content {
                    if let ContentPart::ToolResult { id, .. } = part {
                        result_ids.push(id.as_str());
                    }
                }
                j += 1;
            }
            assert_eq!(
                call_ids, result_ids,
                "tool call ids {call_ids:?} do not match the following result ids {result_ids:?}"
            );
            i = j;
        }
    }

    #[test]
    fn build_context_empty_conversation() {
        let graph = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let config = ContextConfig::default();
        let window = build_context(&graph, &agent_id, &config).unwrap();

        assert_eq!(window.system.role, graphirm_llm::Role::System);
        assert!(window.messages.is_empty());
    }

    #[test]
    fn build_context_excludes_compacted_nodes() {
        let graph = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut prev_id: Option<NodeId> = None;
        for i in 0..10 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
                role: role.to_string(),
                content: format!("Message {i}"),
                token_count: None,
            }));
            node.created_at = Utc::now() - Duration::hours(10 - i as i64);
            node.updated_at = node.created_at;

            if i < 5 {
                node.metadata = serde_json::json!({"compacted": true});
            }

            let node_id = node.id.clone();
            graph.add_node(node).unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    node_id.clone(),
                ))
                .unwrap();
            if let Some(pid) = &prev_id {
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::RespondsTo,
                        node_id.clone(),
                        pid.clone(),
                    ))
                    .unwrap();
            }
            prev_id = Some(node_id);
        }

        let summary = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "session_summary".to_string(),
            entity_type: "compaction".to_string(),
            summary: "Summary of first 5 messages.".to_string(),
            confidence: 1.0,
        }));
        let summary_id = summary.id.clone();
        graph.add_node(summary).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                summary_id.clone(),
            ))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            enable_compaction: false,
            ..ContextConfig::default()
        };

        let window = build_context(&graph, &agent_id, &config).unwrap();

        let all_text: String = window
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");

        for i in 0..5 {
            assert!(
                !all_text.contains(&format!("Message {i}")),
                "Compacted 'Message {i}' should not appear in context"
            );
        }

        assert!(
            all_text.contains("Message 9"),
            "Non-compacted 'Message 9' should appear in context"
        );
    }

    #[test]
    fn build_context_includes_content_nodes() {
        let graph = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Fix the bug".to_string(),
            token_count: None,
        }));
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let asst_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "I'll fix main.rs".to_string(),
            token_count: None,
        }));
        let asst_id = asst_msg.id.clone();
        graph.add_node(asst_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                asst_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                asst_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let file_node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("main.rs".to_string()),
            body: "fn main() { fixed() }".to_string(),
            language: Some("rust".to_string()),
        }));
        let file_id = file_node.id.clone();
        graph.add_node(file_node).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Modifies,
                asst_id.clone(),
                file_id.clone(),
            ))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };

        let window = build_context(&graph, &agent_id, &config).unwrap();

        let all_text: String = window
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            all_text.contains("main.rs") || all_text.contains("fixed()"),
            "Context should include the modified file content"
        );
    }

    #[test]
    fn build_context_with_stats_empty_no_briefing() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let (_window, stats) =
            super::build_context_with_stats(&graph, &agent_id, &ContextConfig::default()).unwrap();
        assert_eq!(stats.knowledge_count, 0);
        assert_eq!(stats.cross_session_links_count, 0);
        assert_eq!(stats.pinned_conventions_count, 0);
        assert!(!stats.repo_briefing_included);
        assert!(!stats.compaction_triggered);
    }

    #[test]
    fn build_context_with_stats_repo_briefing_flag() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let config = ContextConfig {
            system_prompt: "sys\n\n---\n## Repo Briefing\nhello\n---".to_string(),
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert!(stats.repo_briefing_included);
    }

    #[test]
    fn build_context_with_stats_counts_knowledge_in_supplemental() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Remember this".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let mut kn = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "fact".to_string(),
            entity_type: "note".to_string(),
            summary: "Important fact about the module.".to_string(),
            confidence: 1.0,
        }));
        kn.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let kn_id = kn.id.clone();
        graph.add_node(kn).unwrap();
        graph
            .add_edge(GraphEdge::new(EdgeType::Reads, user_id.clone(), kn_id))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(stats.knowledge_count, 1);
        assert!(stats.graph_token_percentage > 0.0);
    }

    #[test]
    fn build_context_with_stats_pinned_knowledge() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Go".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let mut kn = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "rule".to_string(),
            entity_type: "convention".to_string(),
            summary: "Always run fmt.".to_string(),
            confidence: 1.0,
        }));
        kn.metadata["session_id"] = serde_json::json!(&agent_id.0);
        kn.metadata["pinned"] = serde_json::json!(true);
        let kn_id = kn.id.clone();
        graph.add_node(kn).unwrap();
        graph
            .add_edge(GraphEdge::new(EdgeType::Reads, user_id, kn_id))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(stats.pinned_conventions_count, 1);
        assert_eq!(stats.knowledge_count, 1);
    }

    #[test]
    fn build_context_with_stats_cross_session_relates_to() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hi".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let mut local = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "local".to_string(),
            entity_type: "note".to_string(),
            summary: "Local note".to_string(),
            confidence: 1.0,
        }));
        local.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let local_id = local.id.clone();

        let mut other = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: "other".to_string(),
            entity_type: "note".to_string(),
            summary: "Other session".to_string(),
            confidence: 1.0,
        }));
        other.metadata["session_id"] = serde_json::json!("session-other");
        let other_id = other.id.clone();

        graph.add_node(local).unwrap();
        graph.add_node(other).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RelatesTo,
                local_id.clone(),
                other_id,
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(EdgeType::Reads, user_id, local_id))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(stats.cross_session_links_count, 1);
    }

    #[test]
    fn build_context_with_stats_two_knowledge_nodes_selected() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hi".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        for i in 0..2 {
            let mut kn = GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: format!("k{i}"),
                entity_type: "note".to_string(),
                summary: format!("Summary {i}"),
                confidence: 1.0,
            }));
            kn.metadata["session_id"] = serde_json::json!(&agent_id.0);
            let kn_id = kn.id.clone();
            graph.add_node(kn).unwrap();
            graph
                .add_edge(GraphEdge::new(EdgeType::Reads, user_id.clone(), kn_id))
                .unwrap();
        }

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            max_content_nodes: 20,
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(stats.knowledge_count, 2);
    }

    #[test]
    fn build_context_with_stats_content_supplemental_tokens() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Read file".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id.clone(),
            ))
            .unwrap();

        let file = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("x.rs".to_string()),
            body: "fn x() {}".to_string(),
            language: Some("rust".to_string()),
        }));
        let file_id = file.id.clone();
        graph.add_node(file).unwrap();
        graph
            .add_edge(GraphEdge::new(EdgeType::Reads, user_id, file_id))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 10_000,
            system_prompt: "Help.".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let (_window, stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(stats.knowledge_count, 0);
        assert!(stats.graph_token_percentage > 0.0);
    }

    #[test]
    fn build_context_matches_build_context_with_stats_window() {
        let graph = GraphStore::open_memory().unwrap();
        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test".to_string(),
            model: "mock".to_string(),
            system_prompt: None,
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Hello".to_string(),
            token_count: None,
        }));
        user_msg.metadata["session_id"] = serde_json::json!(&agent_id.0);
        let user_id = user_msg.id.clone();
        graph.add_node(user_msg).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id.clone(),
                user_id,
            ))
            .unwrap();

        let config = ContextConfig {
            max_tokens: 5000,
            system_prompt: "S".to_string(),
            guaranteed_recent_turns: 2,
            ..ContextConfig::default()
        };
        let w1 = super::build_context(&graph, &agent_id, &config).unwrap();
        let (w2, _stats) = super::build_context_with_stats(&graph, &agent_id, &config).unwrap();
        assert_eq!(w1.total_tokens, w2.total_tokens);
        assert_eq!(w1.messages.len(), w2.messages.len());
    }

    #[test]
    fn integration_30_turn_session_with_tool_calls() {
        let graph = GraphStore::open_memory().unwrap();

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "coder".to_string(),
            model: "claude-sonnet".to_string(),
            system_prompt: Some("You are a Rust expert.".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let mut prev_id: Option<NodeId> = None;
        let mut all_msg_ids = Vec::new();

        for turn in 0..30 {
            let mut user_msg = GraphNode::new(NodeType::Interaction(InteractionData {
                role: "user".to_string(),
                content: format!("Turn {turn}: Please fix the bug in module_{}.rs", turn % 5),
                token_count: None,
            }));
            user_msg.created_at = Utc::now() - Duration::minutes((30 - turn) as i64 * 10);
            user_msg.updated_at = user_msg.created_at;
            let user_id = user_msg.id.clone();
            let user_created_at = user_msg.created_at;
            graph.add_node(user_msg).unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    user_id.clone(),
                ))
                .unwrap();
            if let Some(pid) = &prev_id {
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::RespondsTo,
                        user_id.clone(),
                        pid.clone(),
                    ))
                    .unwrap();
            }
            all_msg_ids.push(user_id.clone());

            let mut asst_msg = GraphNode::new(NodeType::Interaction(InteractionData {
                role: "assistant".to_string(),
                content: format!("Turn {turn}: I'll read and fix module_{}.rs now.", turn % 5),
                token_count: None,
            }));
            asst_msg.created_at = user_created_at + Duration::seconds(30);
            asst_msg.updated_at = asst_msg.created_at;
            let asst_id = asst_msg.id.clone();
            graph.add_node(asst_msg).unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    asst_id.clone(),
                ))
                .unwrap();
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::RespondsTo,
                    asst_id.clone(),
                    user_id.clone(),
                ))
                .unwrap();

            if turn % 3 == 0 {
                let file = GraphNode::new(NodeType::Content(ContentData {
                    content_type: "file".to_string(),
                    path: Some(format!("src/module_{}.rs", turn % 5)),
                    body: format!("// Fixed in turn {turn}\nfn fixed_function() {{}}\n"),
                    language: Some("rust".to_string()),
                }));
                let file_id = file.id.clone();
                graph.add_node(file).unwrap();
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::Modifies,
                        asst_id.clone(),
                        file_id.clone(),
                    ))
                    .unwrap();
            }

            if turn % 5 == 0 {
                let read_file = GraphNode::new(NodeType::Content(ContentData {
                    content_type: "file".to_string(),
                    path: Some(format!("src/module_{}.rs", turn % 5)),
                    body: format!("// Original content of module_{}\n", turn % 5),
                    language: Some("rust".to_string()),
                }));
                let rf_id = read_file.id.clone();
                graph.add_node(read_file).unwrap();
                graph
                    .add_edge(GraphEdge::new(
                        EdgeType::Reads,
                        asst_id.clone(),
                        rf_id.clone(),
                    ))
                    .unwrap();
            }

            prev_id = Some(asst_id.clone());
            all_msg_ids.push(asst_id);
        }

        let config = ContextConfig {
            max_tokens: 300,
            system_prompt: "You are a Rust expert.".to_string(),
            guaranteed_recent_turns: 4,
            max_content_nodes: 5,
            recency_decay: 0.05,
            enable_compaction: false,
            ..ContextConfig::default()
        };

        let window = build_context(&graph, &agent_id, &config).unwrap();

        assert_eq!(window.system.role, graphirm_llm::Role::System);
        assert!(
            window.messages.len() >= 4,
            "Should include at least 4 guaranteed recent turns, got {}",
            window.messages.len()
        );
        assert!(
            window.total_tokens <= config.max_tokens,
            "Total tokens {} exceeds budget {}",
            window.total_tokens,
            config.max_tokens
        );

        let all_text: String = window
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|p| match p {
                graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            all_text.contains("Turn 29"),
            "Most recent turn should be in context"
        );
        assert!(
            all_text.contains("Turn 28"),
            "Second most recent turn should be in context"
        );
        // With a tight 300-token budget and 60 total messages, we expect far fewer
        assert!(
            window.messages.len() < 60,
            "Budget should limit messages, got {} (60 = all interaction messages)",
            window.messages.len()
        );

        let has_file_ref = all_text.contains("module_") || all_text.contains(".rs");
        assert!(
            has_file_ref,
            "Context should include relevant file references"
        );
    }

    #[test]
    fn fit_to_budget_selects_top_scored() {
        let make_scored = |content: &str, score: f64, tokens: usize| -> ScoredNode {
            ScoredNode {
                node: GraphNode::new(NodeType::Interaction(InteractionData {
                    role: "user".to_string(),
                    content: content.to_string(),
                    token_count: None,
                })),
                score,
                token_estimate: tokens,
            }
        };

        let scored = vec![
            make_scored("low", 0.1, 10),
            make_scored("high", 0.9, 10),
            make_scored("medium", 0.5, 10),
            make_scored("very-high", 0.95, 10),
            make_scored("medium2", 0.4, 10),
        ];

        // Budget for 30 tokens → fits 3 nodes of 10 tokens each
        let selected = fit_to_budget(scored, 30);
        assert_eq!(selected.len(), 3);

        assert!(selected[0].score > selected[1].score);
        assert!(selected[1].score > selected[2].score);

        assert!((selected[0].score - 0.95).abs() < f64::EPSILON);
        assert!((selected[1].score - 0.9).abs() < f64::EPSILON);
        assert!((selected[2].score - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn fit_to_budget_respects_token_limit() {
        let make_scored = |tokens: usize, score: f64| -> ScoredNode {
            ScoredNode {
                node: GraphNode::new(NodeType::Interaction(InteractionData {
                    role: "user".to_string(),
                    content: "x".to_string(),
                    token_count: None,
                })),
                score,
                token_estimate: tokens,
            }
        };

        let scored = vec![
            make_scored(50, 0.9), // takes 50/100
            make_scored(40, 0.8), // takes 90/100
            make_scored(30, 0.7), // would need 120 → skip
            make_scored(10, 0.6), // takes 100/100
            make_scored(5, 0.5),  // would need 105 → skip
        ];

        let selected = fit_to_budget(scored, 100);
        assert_eq!(selected.len(), 3);
        let total: usize = selected.iter().map(|s| s.token_estimate).sum();
        assert!(
            total <= 100,
            "Total tokens {total} should fit in budget 100"
        );
        assert_eq!(total, 100); // 50 + 40 + 10
    }

    #[test]
    fn fit_to_budget_empty_input() {
        let selected = fit_to_budget(vec![], 1000);
        assert!(selected.is_empty());
    }

    #[test]
    fn fit_to_budget_zero_budget() {
        let scored = vec![ScoredNode {
            node: GraphNode::new(NodeType::Interaction(InteractionData {
                role: "user".to_string(),
                content: "test".to_string(),
                token_count: None,
            })),
            score: 1.0,
            token_estimate: 10,
        }];
        let selected = fit_to_budget(scored, 0);
        assert!(selected.is_empty());
    }

    #[test]
    fn score_node_composite_ranking() {
        let graph = GraphStore::open_memory().unwrap();
        let config = ContextConfig::default();

        let current_turn = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "Fix the bug in main.rs".to_string(),
            token_count: None,
        }));
        let ct_id = current_turn.id.clone();
        graph.add_node(current_turn.clone()).unwrap();

        let mut old_msg = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "I can help with that.".to_string(),
            token_count: None,
        }));
        old_msg.created_at = Utc::now() - Duration::hours(10);
        old_msg.updated_at = old_msg.created_at;
        let old_id = old_msg.id.clone();
        graph.add_node(old_msg.clone()).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                ct_id.clone(),
                old_id.clone(),
            ))
            .unwrap();

        let file_node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("main.rs".to_string()),
            body: "fn main() { panic!() }".to_string(),
            language: Some("rust".to_string()),
        }));
        let file_id = file_node.id.clone();
        graph.add_node(file_node.clone()).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Modifies,
                ct_id.clone(),
                file_id.clone(),
            ))
            .unwrap();

        let pr_vec = graph.pagerank().unwrap();
        let pagerank_scores: HashMap<NodeId, f64> = pr_vec.into_iter().collect();
        let distances = bfs_distances(&graph, &ct_id, 10).unwrap();

        let score_old =
            score_node(&old_msg, &pagerank_scores, &distances, &config, &graph).unwrap();
        let score_file =
            score_node(&file_node, &pagerank_scores, &distances, &config, &graph).unwrap();

        assert!(
            score_file > score_old,
            "Recent file with Modifies edge ({score_file}) should outscore \
             10h-old message with RespondsTo edge ({score_old})"
        );
    }

    #[test]
    fn score_node_recency_only_ignores_pagerank_and_distance() {
        let graph = GraphStore::open_memory().unwrap();
        let config = ContextConfig {
            recency_only: true,
            ..ContextConfig::default()
        };

        let mut old = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "old decision".to_string(),
            token_count: None,
        }));
        old.created_at = Utc::now() - Duration::hours(100);
        old.updated_at = old.created_at;
        let id = old.id.clone();
        graph.add_node(old.clone()).unwrap();

        let mut pagerank_scores = HashMap::new();
        pagerank_scores.insert(id.clone(), 1.0);
        let mut distances = HashMap::new();
        distances.insert(id.clone(), 0);

        let score = score_node(&old, &pagerank_scores, &distances, &config, &graph).unwrap();
        let expected = W_RECENCY * score_recency(&old, config.recency_decay);
        assert!(
            (score - expected).abs() < 1e-9,
            "recency-only score {score} != recency term {expected}"
        );
        assert!(
            score < 0.01,
            "a 100h-old node must not keep PageRank or distance, got {score}"
        );
    }

    /// Flags off must keep the pre-change score: recency 0.3, edge 0.2,
    /// distance 0.3, PageRank 0.2. Context selection then keeps the node
    /// that formula ranks first when the budget fits only one of them.
    #[test]
    fn flags_off_match_pre_change_score_and_selection() {
        let agent_cfg = crate::config::AgentConfig::default();
        assert!(!agent_cfg.recency_only);
        assert!(!agent_cfg.fresh_graph_per_session);

        let graph = GraphStore::open_memory().unwrap();
        let mut config = ContextConfig {
            recency_only: false,
            guaranteed_recent_turns: 1,
            tail_max_fraction: 0.9,
            system_prompt: "sys".to_string(),
            ..ContextConfig::default()
        };

        let agent = GraphNode::new(NodeType::Agent(AgentData {
            name: "test-agent".to_string(),
            model: "mock".to_string(),
            system_prompt: Some("sys".to_string()),
            status: "running".to_string(),
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        let same_age = Utc::now() - Duration::hours(2);
        let mut older = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "old aa bb cc dd".to_string(),
            token_count: None,
        }));
        older.created_at = same_age;
        older.updated_at = same_age;
        let older_id = older.id.clone();
        graph.add_node(older.clone()).unwrap();

        let mut mid = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "mid aa bb cc dd".to_string(),
            token_count: None,
        }));
        mid.created_at = same_age;
        mid.updated_at = same_age;
        let mid_id = mid.id.clone();
        graph.add_node(mid.clone()).unwrap();

        let current = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "CURRENT".to_string(),
            token_count: None,
        }));
        let current_id = current.id.clone();
        graph.add_node(current).unwrap();

        for id in [&older_id, &mid_id, &current_id] {
            graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    id.clone(),
                ))
                .unwrap();
        }
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                mid_id.clone(),
                older_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                current_id.clone(),
                mid_id.clone(),
            ))
            .unwrap();

        let pr_vec = graph.pagerank().unwrap();
        let pagerank_scores: HashMap<NodeId, f64> = pr_vec.into_iter().collect();
        let distances = bfs_distances(&graph, &current_id, 10).unwrap();

        let pre_change = |node: &GraphNode| -> f64 {
            let recency = score_recency(node, config.recency_decay);
            let edge_raw = score_edge_weights(&node.id, &graph, &config.edge_weights).unwrap();
            let edge_normalized = edge_raw / (1.0 + edge_raw);
            let distance = score_graph_distance(&node.id, &distances);
            let pagerank = pagerank_scores
                .get(&node.id)
                .copied()
                .unwrap_or(0.0)
                .min(1.0);
            // Weights frozen at the values from before the flag: 0.3, 0.2, 0.3, 0.2.
            0.3 * recency + 0.2 * edge_normalized + 0.3 * distance + 0.2 * pagerank
        };

        let score_mid = score_node(&mid, &pagerank_scores, &distances, &config, &graph).unwrap();
        let score_old = score_node(&older, &pagerank_scores, &distances, &config, &graph).unwrap();
        assert!((score_mid - pre_change(&mid)).abs() < 1e-12);
        assert!((score_old - pre_change(&older)).abs() < 1e-12);
        assert!(
            score_mid > score_old,
            "mid {score_mid} should outrank old {score_old} under the pre-change weights"
        );

        let system_tokens = estimate_tokens_str(&config.system_prompt);
        let current_tokens = estimate_tokens_str("CURRENT");
        let one_older = estimate_tokens_str("mid aa bb cc dd");
        config.max_tokens = system_tokens + current_tokens + one_older;

        let window = build_context(&graph, &agent_id, &config).unwrap();
        let texts: Vec<String> = window
            .messages
            .iter()
            .map(|message| {
                message
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        graphirm_llm::ContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<String>()
            })
            .collect();
        assert!(
            texts.iter().any(|text| text.contains("mid aa bb cc dd")),
            "selected {texts:?}"
        );
        assert!(
            texts.iter().any(|text| text.contains("CURRENT")),
            "selected {texts:?}"
        );
        assert!(
            texts.iter().all(|text| !text.contains("old aa bb cc dd")),
            "budget should drop the lower pre-change score, selected {texts:?}"
        );
    }

    #[test]
    fn score_node_all_components_contribute() {
        let graph = GraphStore::open_memory().unwrap();
        let config = ContextConfig::default();

        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "test".to_string(),
            token_count: None,
        }));
        let id = node.id.clone();
        graph.add_node(node.clone()).unwrap();

        let mut pagerank_scores = HashMap::new();
        pagerank_scores.insert(id.clone(), 0.5);

        let mut distances = HashMap::new();
        distances.insert(id.clone(), 0);

        let score = score_node(&node, &pagerank_scores, &distances, &config, &graph).unwrap();

        assert!(score > 0.5, "Score should be substantial, got {score}");
        assert!(score < 1.0, "Score should be below 1.0, got {score}");
    }

    #[test]
    fn bfs_distances_from_start() {
        let graph = GraphStore::open_memory().unwrap();

        let make_node = |content: &str| {
            GraphNode::new(NodeType::Interaction(InteractionData {
                role: "user".to_string(),
                content: content.to_string(),
                token_count: None,
            }))
        };

        let a = make_node("a");
        let a_id = a.id.clone();
        let b = make_node("b");
        let b_id = b.id.clone();
        let c = make_node("c");
        let c_id = c.id.clone();
        let d = make_node("d");
        let d_id = d.id.clone();

        graph.add_node(a).unwrap();
        graph.add_node(b).unwrap();
        graph.add_node(c).unwrap();
        graph.add_node(d).unwrap();

        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                a_id.clone(),
                b_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                b_id.clone(),
                c_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                c_id.clone(),
                d_id.clone(),
            ))
            .unwrap();

        let distances = bfs_distances(&graph, &a_id, 10).unwrap();
        assert_eq!(distances[&a_id], 0);
        assert_eq!(distances[&b_id], 1);
        assert_eq!(distances[&c_id], 2);
        assert_eq!(distances[&d_id], 3);
    }

    #[test]
    fn bfs_distances_respects_max_depth() {
        let graph = GraphStore::open_memory().unwrap();

        let make_node = |c: &str| {
            GraphNode::new(NodeType::Interaction(InteractionData {
                role: "user".to_string(),
                content: c.to_string(),
                token_count: None,
            }))
        };

        let a = make_node("a");
        let a_id = a.id.clone();
        let b = make_node("b");
        let b_id = b.id.clone();
        let c = make_node("c");
        let c_id = c.id.clone();
        graph.add_node(a).unwrap();
        graph.add_node(b).unwrap();
        graph.add_node(c).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                a_id.clone(),
                b_id.clone(),
            ))
            .unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::RespondsTo,
                b_id.clone(),
                c_id.clone(),
            ))
            .unwrap();

        let distances = bfs_distances(&graph, &a_id, 1).unwrap();
        assert!(distances.contains_key(&a_id));
        assert!(distances.contains_key(&b_id));
        assert!(
            !distances.contains_key(&c_id),
            "C should be beyond max_depth=1"
        );
    }

    #[test]
    fn score_graph_distance_values() {
        let mut distances = HashMap::new();
        let id_0 = NodeId::from("n0");
        let id_1 = NodeId::from("n1");
        let id_3 = NodeId::from("n3");
        let id_missing = NodeId::from("missing");

        distances.insert(id_0.clone(), 0);
        distances.insert(id_1.clone(), 1);
        distances.insert(id_3.clone(), 3);

        assert!((score_graph_distance(&id_0, &distances) - 1.0).abs() < f64::EPSILON);
        assert!((score_graph_distance(&id_1, &distances) - 0.5).abs() < f64::EPSILON);
        assert!((score_graph_distance(&id_3, &distances) - 0.25).abs() < f64::EPSILON);
        assert!((score_graph_distance(&id_missing, &distances) - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn score_graph_distance_neighbor_beats_distant() {
        let mut distances = HashMap::new();
        let near = NodeId::from("near");
        let far = NodeId::from("far");
        distances.insert(near.clone(), 1);
        distances.insert(far.clone(), 5);

        assert!(
            score_graph_distance(&near, &distances) > score_graph_distance(&far, &distances),
            "Neighbor should score higher than 5-hop node"
        );
    }

    #[test]
    fn score_edge_weights_modifies_higher_than_reads() {
        let graph = GraphStore::open_memory().unwrap();
        let weights = EdgeWeights::default();

        let a = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "I'll edit that file.".to_string(),
            token_count: None,
        }));
        let content = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("main.rs".to_string()),
            body: "fn main() {}".to_string(),
            language: Some("rust".to_string()),
        }));
        let a_id = a.id.clone();
        let content_id = content.id.clone();
        graph.add_node(a).unwrap();
        graph.add_node(content.clone()).unwrap();
        graph
            .add_edge(GraphEdge::new(
                EdgeType::Modifies,
                a_id.clone(),
                content_id.clone(),
            ))
            .unwrap();

        let b = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "Let me read that.".to_string(),
            token_count: None,
        }));
        let content2 = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("lib.rs".to_string()),
            body: "pub mod store;".to_string(),
            language: Some("rust".to_string()),
        }));
        let b_id = b.id.clone();
        let c2_id = content2.id.clone();
        graph.add_node(b).unwrap();
        graph.add_node(content2).unwrap();
        graph
            .add_edge(GraphEdge::new(EdgeType::Reads, b_id.clone(), c2_id.clone()))
            .unwrap();

        let score_a = score_edge_weights(&a_id, &graph, &weights).unwrap();
        let score_b = score_edge_weights(&b_id, &graph, &weights).unwrap();
        assert!(
            score_a > score_b,
            "Modifies ({score_a}) should score higher than Reads ({score_b})"
        );
    }

    #[test]
    fn score_edge_weights_no_edges_scores_zero() {
        let graph = GraphStore::open_memory().unwrap();
        let weights = EdgeWeights::default();

        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "isolated".to_string(),
            token_count: None,
        }));
        let id = node.id.clone();
        graph.add_node(node).unwrap();

        let score = score_edge_weights(&id, &graph, &weights).unwrap();
        assert!(
            (score - 0.0).abs() < f64::EPSILON,
            "Isolated node should score 0.0"
        );
    }

    #[test]
    fn score_edge_weights_multiple_edges_sum() {
        let graph = GraphStore::open_memory().unwrap();
        let weights = EdgeWeights::default();

        let agent = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "assistant".to_string(),
            content: "working".to_string(),
            token_count: None,
        }));
        let agent_id = agent.id.clone();
        graph.add_node(agent).unwrap();

        // Agent modifies two files and reads one
        for i in 0..3 {
            let content = GraphNode::new(NodeType::Content(ContentData {
                content_type: "file".to_string(),
                path: Some(format!("file{i}.rs")),
                body: "code".to_string(),
                language: Some("rust".to_string()),
            }));
            let cid = content.id.clone();
            graph.add_node(content).unwrap();
            let et = if i < 2 {
                EdgeType::Modifies
            } else {
                EdgeType::Reads
            };
            graph
                .add_edge(GraphEdge::new(et, agent_id.clone(), cid))
                .unwrap();
        }

        let score = score_edge_weights(&agent_id, &graph, &weights).unwrap();
        // 2 * Modifies(1.0) + 1 * Reads(0.6) = 2.6
        assert!(
            (score - 2.6).abs() < f64::EPSILON,
            "Expected 2.6, got {score}"
        );
    }

    #[test]
    fn score_recency_recent_node_scores_high() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "just now".to_string(),
            token_count: None,
        }));
        // Node was just created → hours ≈ 0 → e^0 = 1.0
        let score = score_recency(&node, 0.1);
        assert!(
            score > 0.99,
            "Recent node should score near 1.0, got {score}"
        );
    }

    #[test]
    fn score_recency_old_node_scores_low() {
        let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "old message".to_string(),
            token_count: None,
        }));
        // Set created_at to 24 hours ago
        node.created_at = Utc::now() - Duration::hours(24);
        node.updated_at = node.created_at;

        let score = score_recency(&node, 0.1);
        // e^(-0.1 * 24) = e^(-2.4) ≈ 0.0907
        assert!(
            score < 0.15,
            "24h-old node with decay=0.1 should score low, got {score}"
        );
        assert!(score > 0.05, "Score should be positive, got {score}");
    }

    #[test]
    fn score_recency_one_hour_beats_twenty_four_hours() {
        let mut recent = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "1h ago".to_string(),
            token_count: None,
        }));
        recent.created_at = Utc::now() - Duration::hours(1);

        let mut old = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "24h ago".to_string(),
            token_count: None,
        }));
        old.created_at = Utc::now() - Duration::hours(24);

        let score_recent = score_recency(&recent, 0.1);
        let score_old = score_recency(&old, 0.1);
        assert!(
            score_recent > score_old,
            "1h ago ({score_recent}) should score higher than 24h ago ({score_old})"
        );
    }

    #[test]
    fn score_recency_higher_decay_penalizes_more() {
        let mut node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".to_string(),
            content: "test".to_string(),
            token_count: None,
        }));
        node.created_at = Utc::now() - Duration::hours(5);

        let score_gentle = score_recency(&node, 0.05);
        let score_harsh = score_recency(&node, 0.5);
        assert!(
            score_gentle > score_harsh,
            "Lower decay ({score_gentle}) should give higher score than higher decay ({score_harsh})"
        );
    }

    #[test]
    fn estimate_tokens_code_content() {
        let node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some("main.rs".to_string()),
            body: "fn main() {\n    println!(\"Hello, world!\");\n}".to_string(),
            language: Some("rust".to_string()),
        }));
        let tokens = estimate_tokens(&node);
        assert!(tokens > 0);
        assert!(tokens < 100);
    }

    #[test]
    fn test_context_config_segment_filter_default_is_none() {
        let config = ContextConfig::default();
        assert!(config.segment_filter.is_none());
    }

    #[test]
    fn test_node_to_message_filtered_non_segmented_uses_standard_path() {
        let node = GraphNode::new(NodeType::Interaction(InteractionData {
            role: "user".into(),
            content: "hello".into(),
            token_count: None,
        }));
        let store = GraphStore::open_memory().unwrap();
        let result = node_to_message_filtered(&node, &store, Some(&["code".to_string()]));
        assert!(result.is_some());
    }
}
