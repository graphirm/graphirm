//! Graphirm HTTP server — axum-based REST + SSE API.
//!
//! Exposes the graph store and agent loop over HTTP so web UIs, SDKs, and
//! third-party integrations can manage sessions, submit prompts, query the
//! graph, and stream real-time agent events.

pub mod access;
pub mod error;
pub mod export;
pub mod middleware;
pub mod request_log;
pub mod routes;
pub mod sdk;
pub mod session;
pub mod sse;
pub mod state;
pub mod types;

pub use session::{mark_interrupted_sessions, restore_sessions_from_graph};

// Re-export the most commonly used types at the crate root.
pub use error::ServerError;
pub use routes::create_router;
pub use state::{AppState, SessionHandle, next_test_rate_limit_shard};
pub use types::{
    CreateSessionRequest, ErrorResponse, GraphResponse, HealthResponse, PromptRequest, SessionId,
    SessionResponse, SessionStatus, SseEvent, SseEventType, SubgraphQuery,
};

/// Build in-memory [`SessionHandle`]s for sessions restored from the graph.
///
/// Mirrors `POST /api/sessions` for HITL: every restored session gets a
/// [`HitlGate`] attached, flagged from `[agent] default_auto_approve` and
/// headless (nobody is watching a restored session), so the reported
/// `auto_approve` field is truthful and `POST /api/sessions/{id}/auto-approve`
/// re-gates the loop. Configured judges are attached as on create.
///
/// A session whose conversation cannot be read is left out, with an error in the log.
pub fn build_restored_session_handles(
    graph: &Arc<GraphStore>,
    agent_config: &AgentConfig,
    memory_retriever: Option<&Arc<MemoryRetriever>>,
    restored: HashMap<String, SessionMetadata>,
) -> HashMap<SessionId, SessionHandle> {
    let mut handles: HashMap<SessionId, SessionHandle> = HashMap::new();
    for (id_str, meta) in restored {
        let mut config = agent_config.clone();
        config.working_dir = meta
            .workspace_path
            .clone()
            .unwrap_or_else(|| agent_config.working_dir.clone());
        config.workspace_dir = meta.workspace_path.clone();
        config.workspace_name = meta.workspace.clone();
        // A session keeps the reply format it was created with across restarts.
        if let Some(enabled) = meta.reply_pieces {
            config.set_reply_pieces(enabled);
        }
        // So does a session that was created with a model of its own (B-0001, B-0002).
        if meta.explicit_model == Some(true) {
            config.model = meta.model.clone();
            config.model_routing = None;
            config.adaptive_routing = None;
        }

        let hitl = Arc::new(match graphirm_agent::build_judge(&config) {
            Some(judge) => HitlGate::new().with_judge(judge),
            None => HitlGate::new(),
        });
        hitl.set_auto_approve(agent_config.default_auto_approve);
        hitl.set_headless(true);

        let node_id = NodeId(id_str.clone());
        let session = match Session::restore(graph.clone(), node_id, config, meta.created_at) {
            Ok(session) => session.with_hitl(hitl.clone()),
            Err(e) => {
                tracing::error!(session_id = %id_str, "Session not restored: {e}");
                continue;
            }
        };
        let session = if let Some(retriever) = memory_retriever {
            session.with_memory_retriever(retriever.clone())
        } else {
            session
        };
        let handle = SessionHandle {
            display_name: Arc::new(std::sync::RwLock::new(meta.name.clone())),
            session: Arc::new(session),
            signal: CancellationToken::new(),
            join_handle: None,
            status: crate::types::SessionStatus::Idle,
            created_at: meta.created_at,
            hitl,
        };
        handles.insert(SessionId(id_str), handle);
    }
    handles
}

// ── Server entry point ────────────────────────────────────────────────────────

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use tokio::sync::{RwLock, broadcast};
use tokio_util::sync::CancellationToken;
use tracing::info;

use graphirm_agent::knowledge::memory::MemoryRetriever;
use graphirm_agent::{AgentConfig, HitlGate, Session, SessionMetadata};
use graphirm_graph::{GraphStore, nodes::NodeId};
use graphirm_llm::LlmProvider;
use graphirm_tools::ToolRegistry;

/// Configuration for the HTTP server bind address.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Interface to bind to (e.g. `"127.0.0.1"` or `"0.0.0.0"`).
    pub host: String,
    /// TCP port to listen on (must be between 1 and 65535).
    pub port: u16,
    /// Required for `graphirm serve` — passed into [`AppState::api_key`].
    pub api_key: String,
    /// Origins of other sites that may use the API from a browser; empty = none.
    pub allowed_origins: Vec<String>,
}

impl ServerConfig {
    /// Create a new ServerConfig with validation.
    ///
    /// # Errors
    /// Returns an error if the port is not between 1 and 65535.
    pub fn new(host: String, port: u16) -> Result<Self, String> {
        if port == 0 {
            return Err(format!(
                "Invalid port: {}. Port must be between 1 and 65535",
                port
            ));
        }
        Ok(Self {
            host,
            port,
            api_key: String::new(),
            allowed_origins: vec![],
        })
    }

    /// Refuse an empty key and unusable origins. [`start_server`] calls this first.
    ///
    /// # Errors
    /// Returns [`ServerError::Config`] with what to change.
    pub fn validate(&self) -> Result<(), ServerError> {
        access::check_api_key(&self.api_key)?;
        self.allowed_origins
            .iter()
            .try_for_each(|origin| access::check_origin(origin))
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 3000,
            api_key: String::new(),
            allowed_origins: vec![],
        }
    }
}

/// Start the Graphirm HTTP server and block until a Ctrl-C signal is received.
///
/// Builds the [`AppState`], constructs the axum router, binds a TCP listener,
/// and calls [`axum::serve`] with graceful shutdown wired to `SIGINT`.
pub async fn start_server(
    graph: Arc<GraphStore>,
    llm: Arc<dyn LlmProvider>,
    tools: Arc<ToolRegistry>,
    agent_config: AgentConfig,
    server_config: ServerConfig,
    memory_retriever: Option<Arc<MemoryRetriever>>,
    web_dir: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    server_config.validate()?;

    let (event_tx, _) = broadcast::channel::<SseEvent>(1024);

    // A session still `active` was killed mid-run by a previous process.
    match mark_interrupted_sessions(&graph).await {
        Ok(0) => {}
        Ok(n) => info!(
            count = n,
            "Marked sessions interrupted by a previous process"
        ),
        Err(e) => tracing::warn!("Failed to mark interrupted sessions: {e}"),
    }

    // Restore sessions from the graph before accepting connections.
    let restored = restore_sessions_from_graph(&graph, agent_config.workspaces_root.as_deref())
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("Session restoration failed, starting with empty sessions: {e}");
            HashMap::new()
        });

    let initial_sessions =
        build_restored_session_handles(&graph, &agent_config, memory_retriever.as_ref(), restored);

    info!(
        restored_count = initial_sessions.len(),
        "Sessions restored from graph"
    );

    let state = AppState {
        graph,
        llm,
        tools,
        event_tx,
        sessions: Arc::new(RwLock::new(initial_sessions)),
        default_config: agent_config,
        memory_retriever,
        web_dir,
        api_key: server_config.api_key.clone(),
        allowed_origins: server_config.allowed_origins.clone(),
        rate_limit_shard: 0,
    };

    if let Some(ref dir) = state.web_dir {
        info!("Web UI serving from {}", dir.display());
    }

    let shutdown_graph = state.graph.clone();
    let app = create_router(state);
    let addr = format!("{}:{}", server_config.host, server_config.port);

    info!("Starting Graphirm server on {addr}");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    // Runs still in flight are abandoned when the process exits.
    match mark_interrupted_sessions(&shutdown_graph).await {
        Ok(0) => {}
        Ok(n) => info!(
            count = n,
            "Marked in-flight sessions interrupted at shutdown"
        ),
        Err(e) => tracing::warn!("Failed to mark interrupted sessions at shutdown: {e}"),
    }

    info!("Server shutdown complete");
    Ok(())
}

/// Resolve on Ctrl-C, or on SIGTERM (`docker stop`, Coolify redeploys) on Unix.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C handler");
    };
    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("Failed to install SIGTERM handler")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    info!("Shutdown signal received");
}
