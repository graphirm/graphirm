//! HTTP route handlers for the Graphirm REST API.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Json, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use chrono::Utc;
use http::Request as HttpRequest;
use std::net::IpAddr;
use tokio_util::sync::CancellationToken;
use tower_governor::GovernorLayer;
use tower_governor::errors::GovernorError;
use tower_governor::governor::GovernorConfigBuilder;
use tower_governor::key_extractor::{KeyExtractor, PeerIpKeyExtractor};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;

use graphirm_agent::knowledge::memory::MemoryRetriever;
use graphirm_agent::workspace::sanitize_workspace_name;
use graphirm_agent::{AgentConfig, EventBus, HitlDecision, HitlGate, Session, run_agent_loop};
use graphirm_graph::nodes::{AgentData, ContentData};
use graphirm_graph::{
    Direction, EdgeId, EdgeType, GraphEdge, GraphNode, NodeId, NodeType, TaskStatus,
};

use crate::access::{add_web_app_policy, check_origin};
use crate::error::ServerError;
use crate::middleware::{api_key_auth, request_logging};
use crate::sse::{sse_handler, sse_session_handler};
use crate::state::{AppState, SessionHandle};
use crate::types::{
    AnnotationRequest, AutoApproveRequest, ContextReportRow, CreateKnowledgeRequest,
    CreateOutlineItemRequest, CreateSessionRequest, EditInteractionRequest, ExportQuery,
    GraphResponse, HealthResponse, ImportCountsResponse, ListKnowledgeQuery, NodeAction,
    NodeActionRequest, NodeApprovalRequest, NodeApprovalResponse, OutlineQuery,
    PatchGraphNodeRequest, PatchKnowledgeRequest, PatchTaskStatusRequest, PinnedKnowledgeQuery,
    PromptRequest, RateTurnRequest, RenameSessionRequest, RoutingFeedbackRequest,
    SearchKnowledgeQuery, SessionId, SessionResponse, SessionStatus, SseEvent, SseEventType,
    StrategyReport, SubgraphQuery, TraceAnalysisQuery,
};

/// When [`AppState::memory_retriever`] is configured, embed the Knowledge node so semantic
/// `graph_query` and cross-session memory can retrieve it. Failures are logged only.
async fn try_embed_knowledge_for_semantic_search(
    memory_retriever: &Option<Arc<MemoryRetriever>>,
    node_id: &NodeId,
) {
    let Some(retriever) = memory_retriever else {
        return;
    };
    match retriever.embed_knowledge_node(node_id).await {
        Ok(()) => tracing::info!(node_id = %node_id, "Indexed knowledge for semantic search"),
        Err(e) => tracing::warn!(
            node_id = %node_id,
            error = %e,
            "Knowledge saved but embedding failed; semantic graph_query may omit this node until re-embedded"
        ),
    }
}

/// Build a brief workspace context block to inject into the system prompt.
/// Lists up to 20 entries (non-recursive) so the agent knows where it's working.
async fn build_workspace_context(path: &std::path::Path) -> String {
    let mut lines = vec![
        String::from("\n\n## Active Workspace"),
        format!("Path: {}", path.display()),
    ];

    match tokio::fs::read_dir(path).await {
        Ok(mut dir) => {
            let mut entries: Vec<String> = Vec::new();
            let mut truncated = false;
            while let Ok(Some(entry)) = dir.next_entry().await {
                if entries.len() == 20 {
                    truncated = true;
                    break;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                let is_dir = entry.file_type().await.map(|t| t.is_dir()).unwrap_or(false);
                entries.push(if is_dir {
                    format!("  {name}/")
                } else {
                    format!("  {name}")
                });
            }
            entries.sort();
            if truncated {
                entries.push("  ...".to_string());
            }
            if entries.is_empty() {
                lines.push("(empty)".to_string());
            } else {
                lines.push("Contents:".to_string());
                lines.extend(entries);
            }
        }
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "could not read workspace dir for context injection");
            lines.push("(could not read directory)".to_string());
        }
    }

    lines.join("\n")
}

/// Burst size for the per-IP limiter. Unset, empty, or non-positive values stay at 60.
pub(crate) fn rate_limit_burst(raw: Option<&str>) -> u32 {
    raw.and_then(|value| value.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(60)
}

/// Rate-limit response. tower_governor truncates the wait to whole seconds, so a
/// sub-second wait arrives as 0 and tells the client to retry immediately.
/// The wait sent here is at least one second, in both the header and the body.
pub(crate) fn governor_error_response(error: GovernorError) -> Response<Body> {
    match error {
        GovernorError::TooManyRequests { wait_time, .. } => {
            let secs = wait_time.max(1);
            let mut response = (
                StatusCode::TOO_MANY_REQUESTS,
                format!("Too Many Requests! Wait for {secs}s"),
            )
                .into_response();
            let value = axum::http::HeaderValue::from_str(&secs.to_string())
                .expect("retry seconds are digits");
            response.headers_mut().insert("retry-after", value.clone());
            response.headers_mut().insert("x-ratelimit-after", value);
            response
        }
        other => {
            let (parts, body) = other.into_response().into_parts();
            Response::from_parts(parts, Body::from(body))
        }
    }
}

/// Build the axum router with all routes wired to shared [`AppState`].
///
/// Middleware applied on the merged router (outermost → innermost):
/// - [`TraceLayer`], request logging, [`CorsLayer`]
///
/// `/api/health` has no API key check and no rate limit. All other routes (including unknown
/// `/api/*` → 404) require `Authorization: Bearer` when an API key is configured, and are
/// rate-limited per IP. SSE routes are rate-limited but hold long connections (each request
/// still counts once at connect time).
pub fn create_router(state: AppState) -> Router {
    // Load the tokenizer here so the first prompt does not wait for it.
    graphirm_agent::warm_token_counter();
    let web_dir = state.web_dir.clone();

    let cors = build_cors_layer(&state.allowed_origins);

    let governor_conf = Arc::new({
        let mut b = GovernorConfigBuilder::default();
        b.period(std::time::Duration::from_secs(1));
        // Default burst is 60. GRAPHIRM_RATE_LIMIT_BURST raises it for a local
        // eval process only; production leaves the variable unset.
        b.burst_size(rate_limit_burst(
            std::env::var("GRAPHIRM_RATE_LIMIT_BURST").ok().as_deref(),
        ));
        b.key_extractor(ShardedIpKeyExtractor {
            shard: state.rate_limit_shard,
        })
        .finish()
        .expect("governor config")
    });

    let health_router = Router::new().route("/api/health", get(health));

    let main_router = Router::new()
        // Session management
        .route("/api/sessions", get(list_sessions).post(create_session))
        .route(
            "/api/sessions/{id}",
            get(get_session)
                .delete(delete_session)
                .patch(rename_session),
        )
        .route("/api/sessions/{id}/prompt", post(prompt_session))
        .route("/api/sessions/{id}/abort", post(abort_session))
        .route("/api/sessions/{id}/messages", get(get_messages))
        .route("/api/sessions/{id}/export", get(export_session))
        .route(
            "/api/sessions/{id}/context-report",
            get(context_report_handler),
        )
        .route("/api/sessions/{id}/children", get(get_children))
        .route(
            "/api/sessions/{id}/outline",
            get(get_session_outline).post(post_session_outline),
        )
        // Graph queries
        .route("/api/graph/{session_id}", get(get_session_graph))
        .route(
            "/api/graph/{session_id}/node/{node_id}",
            get(get_graph_node).patch(patch_graph_node),
        )
        .route(
            "/api/graph/{session_id}/subgraph/{node_id}",
            get(get_subgraph),
        )
        .route("/api/graph/{session_id}/tasks", get(get_tasks))
        .route(
            "/api/graph/{session_id}/tasks/{node_id}",
            patch(patch_session_task_status),
        )
        .route("/api/graph/{session_id}/knowledge", get(get_knowledge))
        .route(
            "/api/graph/{session_id}/node/{node_id}/action",
            post(node_action),
        )
        .route("/api/graph/{session_id}/annotate", post(create_annotation))
        .route("/api/knowledge", post(create_knowledge))
        .route("/api/nodes/{node_id}/approval", post(post_node_approval))
        .route(
            "/api/knowledge/{id}",
            get(get_knowledge_by_id)
                .patch(patch_knowledge)
                .delete(delete_knowledge),
        )
        .route("/api/knowledge/pinned", get(list_pinned_knowledge))
        .route("/api/knowledge/search", get(search_knowledge))
        .route("/api/pieces/search", get(search_pieces))
        .route("/api/knowledge/list", get(list_knowledge))
        .route("/api/interactions/{id}/edit", patch(patch_interaction_edit))
        .route(
            "/api/interactions/{id}/routing-feedback",
            post(post_routing_feedback),
        )
        .route(
            "/api/sessions/{id}/turns/{turn_id}/rating",
            patch(rate_turn),
        )
        .route("/api/routing/report", get(routing_report))
        .route("/api/trace-analysis", get(trace_analysis_report))
        // Import / export
        .route(
            "/api/import",
            post(import_handler).layer(axum::extract::DefaultBodyLimit::max(200 * 1024 * 1024)),
        )
        // HITL pause / resume / auto-approve
        .route("/api/sessions/{id}/pause", post(pause_session))
        .route("/api/sessions/{id}/resume", post(resume_session))
        .route("/api/sessions/{id}/auto-approve", post(toggle_auto_approve))
        // SSE event streams
        .route("/api/events", get(sse_handler))
        .route("/api/events/{session_id}", get(sse_session_handler))
        .fallback(fallback_not_found)
        .layer(GovernorLayer::new(governor_conf).error_handler(governor_error_response));

    let mut router = Router::new()
        .merge(health_router)
        .merge(main_router)
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            api_key_auth,
        ))
        .layer(axum::middleware::from_fn(request_logging))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    if let Some(dir) = web_dir {
        let files = Router::new()
            .fallback_service(ServeDir::new(dir).append_index_html_on_directories(true))
            .layer(axum::middleware::map_response(add_web_app_policy));
        router = router.fallback_service(files);
    }

    router
}

/// Other sites may use the API only when listed. An entry that is not an origin is left out, never widened to "any":
/// `serve` refuses it at start.
fn build_cors_layer(allowed_origins: &[String]) -> CorsLayer {
    let origins: Vec<axum::http::HeaderValue> = allowed_origins
        .iter()
        .filter(|origin| check_origin(origin).is_ok())
        .filter_map(|origin| origin.parse().ok())
        .collect();

    if origins.is_empty() {
        return CorsLayer::new();
    }
    tracing::info!(count = origins.len(), "CORS allowlist active");
    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_methods(Any)
        .allow_headers(Any)
}

async fn fallback_not_found() -> StatusCode {
    StatusCode::NOT_FOUND
}

/// Rate-limit by peer IP + [`AppState::rate_limit_shard`] so in-process tests get isolated buckets.
#[derive(Clone, Copy)]
struct ShardedIpKeyExtractor {
    shard: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct RateLimitKey {
    ip: IpAddr,
    shard: u64,
}

impl KeyExtractor for ShardedIpKeyExtractor {
    type Key = RateLimitKey;

    fn extract<T>(&self, req: &HttpRequest<T>) -> Result<Self::Key, GovernorError> {
        let ip = PeerIpKeyExtractor
            .extract(req)
            .unwrap_or(IpAddr::from([127, 0, 0, 1]));
        Ok(RateLimitKey {
            ip,
            shard: self.shard,
        })
    }
}

// ── Handlers ─────────────────────────────────────────────────────────────────

/// `GET /api/health` — liveness check.
async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let session_count = state.sessions.read().await.len();
    let extraction = match state.default_config.extraction.as_ref() {
        Some(config) if config.enabled => config.backend.health_name().to_string(),
        _ => "disabled".to_string(),
    };
    let memory = if state.memory_retriever.is_some() {
        "on"
    } else {
        "off"
    };
    let cheap = state
        .default_config
        .model_routing
        .as_ref()
        .map(|routing| routing.cheap.as_slice())
        .unwrap_or(&[]);
    let compaction = graphirm_agent::compaction_status(
        state.default_config.enable_compaction,
        &state.default_config.model,
        cheap,
    );
    Json(HealthResponse {
        status: "ok".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        session_count,
        extraction,
        memory: memory.to_string(),
        compaction: compaction.to_string(),
    })
}

/// `POST /api/sessions` — create a new session.
async fn create_session(
    State(state): State<AppState>,
    Json(body): Json<CreateSessionRequest>,
) -> Result<(StatusCode, Json<SessionResponse>), ServerError> {
    let agent_name = body
        .agent
        .clone()
        .unwrap_or_else(|| state.default_config.name.clone());
    // A model named in the request is the model this session runs on: routing would otherwise
    // pick a tier model every turn and ignore it (B-0001).
    let explicit_model = body.model.is_some();
    let model = body
        .model
        .unwrap_or_else(|| state.default_config.model.clone());
    let prefix = format!("{}/", state.llm.provider_name());
    let model = model
        .strip_prefix(&prefix)
        .map(|s| s.to_string())
        .unwrap_or(model);
    let mut config = AgentConfig {
        name: agent_name,
        model,
        ..state.default_config.clone()
    };
    if explicit_model {
        config.model_routing = None;
        config.adaptive_routing = None;
    }
    if body.enable_segments == Some(true) {
        config.segments = Some(graphirm_agent::config::SegmentConfig {
            enabled: true,
            ..graphirm_agent::config::SegmentConfig::default()
        });
    }
    match (body.enable_reply_pieces, body.enable_segments) {
        (Some(true), Some(true)) => {
            return Err(ServerError::BadRequest(
                "enable_reply_pieces and enable_segments cannot both be true".to_string(),
            ));
        }
        (Some(enabled), _) => config.set_reply_pieces(enabled),
        // Asking for segments on a server whose default is reply pieces.
        (None, Some(true)) => config.set_reply_pieces(false),
        _ => {}
    }
    config.segment_filter = body.segment_filter;
    if body.enable_outline == Some(true) {
        config.outline = Some(graphirm_agent::config::OutlineConfig {
            enabled: true,
            ..graphirm_agent::config::OutlineConfig::default()
        });
    }

    // Resolve per-session workspace directory
    if let Some(ref root) = config.workspaces_root {
        let raw_name = body
            .workspace
            .as_deref()
            .or(body.agent.as_deref())
            .unwrap_or("session");
        let ws_name = sanitize_workspace_name(raw_name).unwrap_or_else(|| "session".to_string());
        let ws_path = root.join(&ws_name);
        tokio::fs::create_dir_all(&ws_path).await.map_err(|e| {
            ServerError::Internal(format!(
                "failed to create workspace '{}': {e}",
                ws_path.display()
            ))
        })?;
        config.working_dir = ws_path;
        config.workspace_dir = Some(config.working_dir.clone());
        config.workspace_name = Some(ws_name);
        // Inject workspace path + directory listing into system prompt
        let ws_context = build_workspace_context(&config.working_dir).await;
        config.system_prompt.push_str(&ws_context);
    }

    // Inject compact repo briefing when enabled. A fresh-graph session briefs
    // from its empty store, so prior sessions' knowledge does not leak in.
    let graph_for_session = {
        let shared = state.graph.clone();
        let config_for_graph = config.clone();
        tokio::task::spawn_blocking(move || {
            graphirm_agent::open_session_graph(shared, &config_for_graph)
        })
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Agent)?
    };
    if config.repo_briefing
        && let Some(briefing) = graphirm_agent::briefing::build_repo_briefing(
            &config.working_dir,
            graph_for_session.as_ref(),
        )
        .await
    {
        config.system_prompt.push_str(&briefing);
    }

    // Inject Plan→Build→Verify→Fix problem-solving framework when enabled.
    if config.enforce_work_loop {
        config.system_prompt.push_str(concat!(
            "\n\n## Problem-Solving Framework\n",
            "Work through every task in this order:\n",
            "1. **Plan** — Read the spec and relevant files. Form a clear picture of what to change.\n",
            "2. **Build** — After at most 2 planning messages, make the first `write` or `edit` call. Commit to an approach.\n",
            "3. **Verify** — Run `cargo test` and `cargo clippy -- -D warnings` on the affected crate. Check `git diff`.\n",
            "4. **Fix** — If verification fails, fix only what broke. Do NOT restart from scratch.\n",
            "\nTransition from Plan to Build immediately: once you know what to change, make the first write without further discussion.",
        ));
    }

    // Validate model routing: both tiers must use the same provider backend.
    if let Some(ref routing) = config.model_routing
        && !routing.same_provider()
    {
        tracing::warn!(
            cheap = ?routing.cheap,
            smart = ?routing.smart,
            "model routing tiers use different providers — routing disabled, using single model"
        );
        config.model_routing = None;
    }

    let hitl = Arc::new(match graphirm_agent::build_judge(&config) {
        Some(judge) => HitlGate::new().with_judge(judge),
        None => HitlGate::new(),
    });
    let config_clone = config.clone();
    let mut session =
        tokio::task::spawn_blocking(move || Session::new(graph_for_session, config_clone))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))?
            .map_err(ServerError::Agent)?;
    if explicit_model {
        // Recorded so a restart restores the model; the Agent node alone cannot tell it from the default.
        let graph_for_flag = state.graph.clone();
        let session_id = session.id.clone();
        tokio::task::spawn_blocking(move || -> Result<(), graphirm_graph::GraphError> {
            let mut node = graph_for_flag.get_node(&session_id)?;
            node.metadata["explicit_model"] = serde_json::json!(true);
            graph_for_flag.update_node(&session_id, node)
        })
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    }

    // The HITL gate is always attached; auto-approve decides whether it pauses.
    // The request's `auto_approve` wins; when omitted, `[agent] default_auto_approve`
    // (false by default) decides, so destructive tools (bash, write, edit,
    // delegate_pi) wait for a human unless the client or the config says otherwise.
    // Headless (auto-approve) sessions keep the gate attached so that
    // `POST /api/sessions/{id}/auto-approve {enabled:false}` re-gates the loop,
    // and, with a judge configured, every destructive call is still scored and
    // the verdict recorded on the tool node — never paused (nobody could answer).
    let (headless, auto_approve_source) = match body.auto_approve {
        Some(v) => (v, "body"),
        None => (state.default_config.default_auto_approve, "config_default"),
    };
    if headless {
        hitl.set_auto_approve(true);
        hitl.set_headless(true);
    }
    session = session.with_hitl(hitl.clone());
    tracing::info!(
        session_id = %session.id.0,
        auto_approve = headless,
        source = auto_approve_source,
        "session created"
    );

    if !config.fresh_graph_per_session
        && let Some(ref retriever) = state.memory_retriever
    {
        session = session.with_memory_retriever(retriever.clone());
    }
    let session_id = SessionId(session.id.to_string());
    let now = Utc::now();

    let response = SessionResponse {
        id: session_id.to_string(),
        name: session.agent_config.name.clone(),
        agent: session.agent_config.name.clone(),
        model: session.agent_config.model.clone(),
        created_at: now,
        status: SessionStatus::Idle,
        workspace: session.agent_config.workspace_name.clone(),
        workspace_path: session_workspace_path(&session.agent_config),
        tokens_used: session.llm_tokens_used(),
        max_session_tokens: session.agent_config.max_session_tokens,
        auto_approve: hitl.is_auto_approve(),
        pending_approval: None,
    };

    let handle = SessionHandle {
        display_name: Arc::new(std::sync::RwLock::new(session.agent_config.name.clone())),
        session: Arc::new(session),
        signal: CancellationToken::new(),
        join_handle: None,
        status: SessionStatus::Idle,
        created_at: now,
        hitl,
    };

    state.sessions.write().await.insert(session_id, handle);

    Ok((StatusCode::CREATED, Json(response)))
}

/// `GET /api/sessions/:id` — fetch a single session by ID.
async fn get_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<SessionResponse>, ServerError> {
    let key = SessionId::from(id.as_str());
    let sessions = state.sessions.read().await;
    let handle = sessions
        .get(&key)
        .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

    Ok(Json(session_handle_to_response(&id, handle).await))
}

/// `PATCH /api/sessions/:id` — rename a session.
async fn rename_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<RenameSessionRequest>,
) -> Result<Json<SessionResponse>, ServerError> {
    let name = body.name.trim().to_string();
    if name.is_empty() {
        return Err(ServerError::BadRequest(
            "name must not be empty".to_string(),
        ));
    }

    let key = SessionId::from(id.as_str());

    // Update display_name in-memory and build response while holding the read lock.
    // We clone the Arc<Session> to get the NodeId for the subsequent graph write,
    // which must happen outside the sessions lock (no await inside RwLock guard).
    let (session_arc, response) = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

        *handle
            .display_name
            .write()
            .unwrap_or_else(|e| e.into_inner()) = name.clone();

        let response = session_handle_to_response(&id, handle).await;
        (handle.session.clone(), response)
    }; // sessions read lock released here

    // Persist the new name to the Agent node in the graph store.
    let graph = state.graph.clone();
    let session_node_id = session_arc.id.clone();
    tokio::task::spawn_blocking(move || -> Result<(), graphirm_graph::GraphError> {
        let mut node = graph.get_node(&session_node_id)?;
        if let NodeType::Agent(ref mut data) = node.node_type {
            data.name = name;
        }
        graph.update_node(&session_node_id, node)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    Ok(Json(response))
}

/// `GET /api/sessions` — list all sessions.
async fn list_sessions(
    State(state): State<AppState>,
) -> Result<Json<Vec<SessionResponse>>, ServerError> {
    let sessions = state.sessions.read().await;
    let mut responses = Vec::with_capacity(sessions.len());
    for (id, handle) in sessions.iter() {
        responses.push(session_handle_to_response(&id.to_string(), handle).await);
    }

    Ok(Json(responses))
}

/// `DELETE /api/sessions/:id` — delete a session, cancelling any running agent.
///
/// Cancels the session's agent via its [`CancellationToken`], then spawns a
/// bounded cleanup task (5-second timeout) to await the join handle before it
/// is dropped. This prevents the detached task from writing to the graph after
/// the session has been removed from the map.
///
/// Also removes all graph nodes for this session from SQLite (agent, interactions,
/// content, knowledge scoped to `metadata.session_id`, etc.) so the session does
/// not reappear after restart.
async fn delete_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ServerError> {
    let key = SessionId::from(id.as_str());
    let handle = state
        .sessions
        .write()
        .await
        .remove(&key)
        .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

    handle.signal.cancel();

    if let Some(jh) = handle.join_handle {
        tokio::spawn(async move {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), jh).await;
        });
    }

    let graph = state.graph.clone();
    let sid = id.clone();
    let _deleted = tokio::task::spawn_blocking(move || graph.delete_session_subgraph(&sid))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))??;

    tracing::info!(session_id = %id, nodes_removed = _deleted, "Session graph nodes removed");

    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/sessions/:id/prompt` — submit a user message and start the agent loop.
///
/// Returns 202 Accepted immediately; the agent loop runs in a background task.
async fn prompt_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<PromptRequest>,
) -> Result<StatusCode, ServerError> {
    let key = SessionId::from(id.as_str());

    // Acquire write lock briefly — release before spawning tasks.
    // `add_user_message` is async (uses spawn_blocking), so we clone the Arc
    // and call it after the lock is released to avoid holding a write guard
    // across an await point.
    let (session, cancel, bus) = {
        let mut sessions = state.sessions.write().await;
        let handle = sessions
            .get_mut(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

        if handle.status == SessionStatus::Running {
            return Err(ServerError::BadRequest(
                "Session is already running".to_string(),
            ));
        }

        let cancel = CancellationToken::new();
        handle.signal = cancel.clone();
        handle.status = SessionStatus::Running;

        let mut bus = EventBus::new();
        let rx = bus.subscribe();
        let session = handle.session.clone();

        (session, cancel, (Arc::new(bus), rx))
    }; // write lock released here

    // Record the user message outside the lock so we don't hold a write guard
    // across the async spawn_blocking call inside add_user_message.
    let responds_to = body.context_root.as_ref().map(|s| NodeId::from(s.as_str()));
    let mut user_message = body.content.clone();
    if let Some(ref sc) = body.steer_context
        && (sc.outline_node_id.is_some() || sc.interaction_id.is_some())
    {
        user_message.push_str("\n\n---\n*Scope:*");
        if let Some(ref iid) = sc.interaction_id {
            user_message.push_str(&format!(" interaction `{iid}`"));
        }
        if let Some(ref oid) = sc.outline_node_id {
            user_message.push_str(&format!(" outline `{oid}`"));
        }
        user_message.push('.');
    }
    session
        .add_user_message_with_context(&user_message, responds_to)
        .await
        .map_err(ServerError::Agent)?;

    let (event_bus, mut rx) = bus;
    let event_tx = state.event_tx.clone();
    let relay_session_id = id.clone();

    // Relay agent events to the broadcast channel for SSE clients.
    // This task terminates automatically when the EventBus is dropped at the
    // end of the agent loop task, which closes the mpsc sender and causes
    // rx.recv() to return None.
    tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            let sse = agent_event_to_sse(&relay_session_id, &event);
            let _ = event_tx.send(sse);
        }
    });

    let llm = state.llm.clone();
    let tools = state.tools.clone();
    let sessions = state.sessions.clone();
    let bg_key = key.clone();

    let join_handle = tokio::spawn(async move {
        let result = run_agent_loop(&session, llm.clone(), &tools, &event_bus, &cancel).await;

        // Update status. Do NOT clear join_handle here — storing the handle
        // into the session map happens after this task is spawned, so clearing
        // it here risks overwriting Some(handle) set by the spawner with None.
        // The handle is cleaned up when the session is deleted.
        if let Err(ref e) = result
            && !matches!(
                e,
                graphirm_agent::AgentError::Cancelled
                    | graphirm_agent::AgentError::SessionTokenCapExceeded { .. }
            )
        {
            tracing::error!(session_id = %bg_key, error = %e, "Agent loop failed");
        }

        let mut sessions = sessions.write().await;
        if let Some(h) = sessions.get_mut(&bg_key) {
            h.status = match &result {
                Ok(()) => SessionStatus::Completed,
                Err(graphirm_agent::AgentError::Cancelled) => SessionStatus::Cancelled,
                Err(graphirm_agent::AgentError::SessionTokenCapExceeded { .. }) => {
                    SessionStatus::TokenCapExceeded
                }
                Err(_) => SessionStatus::Failed,
            };
        }

        result
    });

    // Store join handle for later inspection / abort.
    {
        let mut sessions = state.sessions.write().await;
        if let Some(h) = sessions.get_mut(&key) {
            h.join_handle = Some(join_handle);
        }
    }

    Ok(StatusCode::ACCEPTED)
}

/// `POST /api/sessions/{id}/abort` — cancel the running agent loop.
///
/// Signals cancellation via the session's [`CancellationToken`], then takes
/// the join handle and spawns a background cleanup task that awaits completion
/// with a 5-second timeout.
async fn abort_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ServerError> {
    let key = SessionId::from(id.as_str());
    let mut sessions = state.sessions.write().await;
    let handle = sessions
        .get_mut(&key)
        .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

    handle.signal.cancel();
    // Mark cancelled immediately so polling clients see the new status
    // without waiting for the background task to drain.
    handle.status = SessionStatus::Cancelled;

    if let Some(jh) = handle.join_handle.take() {
        tokio::spawn(async move {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), jh).await;
        });
    }

    Ok(StatusCode::NO_CONTENT)
}

// ── Messages & children ───────────────────────────────────────────────────────

/// `GET /api/sessions/{id}/messages` — list Interaction nodes for this session.
async fn get_messages(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let key = SessionId::from(id.as_str());
    let session_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;
        handle.session.id.clone()
    };

    let graph = state.graph.clone();
    let neighbors = tokio::task::spawn_blocking(move || {
        graph.neighbors(&session_id, Some(EdgeType::Produces), Direction::Outgoing)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    let messages: Vec<GraphNode> = neighbors
        .into_iter()
        .filter(|n| matches!(n.node_type, NodeType::Interaction(_)))
        .collect();

    Ok(Json(messages))
}

/// `GET /api/sessions/{id}/export?format=markdown` — export session as a Markdown document.
///
/// Returns a `text/markdown` file attachment with the session's conversation and extracted
/// knowledge. Currently only `format=markdown` is supported (the default).
async fn export_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<ExportQuery>,
) -> Result<axum::response::Response, ServerError> {
    use crate::export::render_session_markdown;
    use axum::http::header;

    if query.format != "markdown" {
        return Err(ServerError::BadRequest(format!(
            "Unsupported export format: '{}'. Only 'markdown' is supported.",
            query.format
        )));
    }

    let key = SessionId::from(id.as_str());
    let (session_node_id, session_name, model, created_at) = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;
        let name = handle
            .display_name
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let model = handle.session.agent_config.model.clone();
        let created_at = handle.session.created_at;
        (handle.session.id.clone(), name, model, created_at)
    };

    let graph = state.graph.clone();
    let session_node_id_clone = session_node_id.clone();
    let (nodes, _edges) =
        tokio::task::spawn_blocking(move || graph.subgraph(&session_node_id_clone, 10))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))?
            .map_err(ServerError::Graph)?;

    let markdown = render_session_markdown(&session_name, &model, created_at, &nodes);

    let filename = format!(
        "session-{}.md",
        session_name
            .chars()
            .map(|c| if c.is_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            })
            .collect::<String>()
    );

    let response = axum::response::Response::builder()
        .status(200)
        .header(header::CONTENT_TYPE, "text/markdown; charset=utf-8")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{filename}\""),
        )
        .body(axum::body::Body::from(markdown))
        .map_err(|e| ServerError::Internal(e.to_string()))?;

    Ok(response)
}

/// `GET /api/sessions/{id}/children` — list subagent sessions spawned by this session.
///
/// Returns an empty list until multi-agent spawning writes `SpawnedBy` edges (Phase 5+).
async fn get_children(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Vec<SessionResponse>>, ServerError> {
    let key = SessionId::from(id.as_str());
    let sessions = state.sessions.read().await;
    let _ = sessions
        .get(&key)
        .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;

    Ok(Json(vec![]))
}

// ── Graph queries ─────────────────────────────────────────────────────────────

/// `GET /api/graph/{session_id}` — return the full subgraph rooted at the session's agent node.
async fn get_session_graph(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Result<Json<GraphResponse>, ServerError> {
    let key = SessionId::from(session_id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
        handle.session.id.clone()
    };

    let graph = state.graph.clone();
    let (nodes, edges) = tokio::task::spawn_blocking(move || graph.subgraph(&session_node_id, 10))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Graph)?;

    Ok(Json(GraphResponse { nodes, edges }))
}

/// `GET /api/graph/{session_id}/node/{node_id}` — fetch a single graph node by ID.
async fn get_graph_node(
    State(state): State<AppState>,
    Path((session_id, node_id)): Path<(String, String)>,
) -> Result<Json<GraphNode>, ServerError> {
    let key = SessionId::from(session_id.as_str());
    {
        let sessions = state.sessions.read().await;
        let _ = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
    }

    let graph = state.graph.clone();
    let target_node_id = NodeId::from(node_id.as_str());
    let node = tokio::task::spawn_blocking(move || graph.get_node(&target_node_id))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|_| ServerError::NotFound(format!("Node not found: {node_id}")))?;

    Ok(Json(node))
}

/// `PATCH /api/graph/{session_id}/node/{node_id}` — update a graph node (outline items, metadata).
async fn patch_graph_node(
    State(state): State<AppState>,
    Path((session_id, node_id)): Path<(String, String)>,
    Json(req): Json<PatchGraphNodeRequest>,
) -> Result<Json<GraphNode>, ServerError> {
    if req.body.is_none() && req.metadata.is_none() {
        return Err(ServerError::BadRequest(
            "at least one of body or metadata is required".to_string(),
        ));
    }
    let key = SessionId::from(session_id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
        handle.session.id.clone()
    };
    let target = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    let node_id_owned = node_id.clone();
    let updated =
        tokio::task::spawn_blocking(move || -> Result<GraphNode, graphirm_graph::GraphError> {
            let (nodes, _) = graph.subgraph(&session_node_id, 15)?;
            if !nodes.iter().any(|n| n.id == target) {
                return Err(graphirm_graph::GraphError::NodeNotFound(node_id_owned));
            }
            let mut node = graph.get_node(&target)?;
            if let Some(b) = req.body {
                match &mut node.node_type {
                    NodeType::Content(c) => {
                        c.body = b;
                    }
                    _ => {
                        return Err(graphirm_graph::GraphError::NodeNotFound(
                            "node is not Content".to_string(),
                        ));
                    }
                }
            }
            if let Some(serde_json::Value::Object(patch_map)) = req.metadata
                && let serde_json::Value::Object(ref mut meta) = node.metadata
            {
                for (k, v) in patch_map {
                    meta.insert(k.clone(), v.clone());
                }
            }
            if let serde_json::Value::Object(ref mut meta) = node.metadata {
                meta.insert("user_edited".to_string(), serde_json::json!(true));
            }
            graph.update_node(&target, node)?;
            graph.get_node(&target)
        })
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(m) => ServerError::NotFound(m),
            other => ServerError::Graph(other),
        })?;

    Ok(Json(updated))
}

/// `GET /api/sessions/:id/outline?interaction_id=...` — list outline_item children of an assistant turn.
async fn get_session_outline(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<OutlineQuery>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let key = SessionId::from(id.as_str());
    {
        let sessions = state.sessions.read().await;
        sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;
    }
    let interaction_id = NodeId::from(q.interaction_id.as_str());
    let graph = state.graph.clone();
    let outline_type = graphirm_agent::knowledge::outline::OUTLINE_CONTENT_TYPE;
    let out = tokio::task::spawn_blocking(move || {
        let children = graph.neighbors(
            &interaction_id,
            Some(EdgeType::Contains),
            Direction::Outgoing,
        )?;
        let mut outline: Vec<GraphNode> = children
            .into_iter()
            .filter(|n| {
                matches!(
                    &n.node_type,
                    NodeType::Content(ContentData { content_type, .. }) if content_type == outline_type
                )
            })
            .collect();
        outline.sort_by_key(|n| {
            n.metadata
                .get("outline_order")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        });
        Ok::<_, graphirm_graph::GraphError>(outline)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;
    Ok(Json(out))
}

/// `POST /api/sessions/:id/outline` — add a user-authored outline_item under an assistant interaction.
async fn post_session_outline(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<CreateOutlineItemRequest>,
) -> Result<Json<GraphNode>, ServerError> {
    let key = SessionId::from(id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {id}")))?;
        handle.session.id.clone()
    };
    let parent_id = NodeId::from(body.parent_interaction_id.as_str());
    let outline_type = graphirm_agent::knowledge::outline::OUTLINE_CONTENT_TYPE.to_string();
    let title = body.title;
    let body_text = body.body;
    let kind = body.kind;
    let graph = state.graph.clone();
    let node = tokio::task::spawn_blocking(move || {
        let (nodes, _) = graph.subgraph(&session_node_id, 20)?;
        if !nodes.iter().any(|n| n.id == parent_id) {
            return Err(graphirm_graph::GraphError::NodeNotFound(
                "parent interaction not in this session graph".to_string(),
            ));
        }
        graph.get_node(&parent_id)?;
        let children = graph.neighbors(
            &parent_id,
            Some(EdgeType::Contains),
            Direction::Outgoing,
        )?;
        let next_order = children
            .iter()
            .filter(|n| {
                matches!(
                    &n.node_type,
                    NodeType::Content(ContentData { content_type, .. }) if content_type == outline_type.as_str()
                )
            })
            .filter_map(|n| n.metadata.get("outline_order").and_then(|v| v.as_u64()))
            .max()
            .unwrap_or(0)
            + 1;

        let body_display = if body_text.is_empty() {
            title.clone()
        } else {
            format!("{}\n\n{}", title, body_text)
        };
        let outline_item_id = NodeId::new();
        let mut meta = serde_json::Map::new();
        meta.insert(
            "outline_kind".to_string(),
            serde_json::Value::String(kind),
        );
        meta.insert(
            "outline_title".to_string(),
            serde_json::Value::String(title),
        );
        meta.insert(
            "outline_item_id".to_string(),
            serde_json::json!(outline_item_id.0),
        );
        meta.insert("outline_source".to_string(), serde_json::json!("user"));
        meta.insert("outline_order".to_string(), serde_json::json!(next_order));
        meta.insert("user_edited".to_string(), serde_json::json!(false));
        meta.insert("user_authored".to_string(), serde_json::json!(true));
        meta.insert("hidden".to_string(), serde_json::json!(false));

        let mut node = GraphNode::new(NodeType::Content(ContentData {
            content_type: outline_type,
            path: None,
            body: body_display,
            language: None,
        }));
        node.metadata = serde_json::Value::Object(meta);
        let nid = graph.add_node(node)?;
        let edge = GraphEdge::new(EdgeType::Contains, parent_id, nid.clone())
            .with_metadata(serde_json::json!({ "order": next_order, "outline": true }));
        graph.add_edge(edge)?;
        graph.get_node(&nid)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;
    Ok(Json(node))
}

/// `GET /api/graph/{session_id}/subgraph/{node_id}` — return a subgraph rooted at any node.
async fn get_subgraph(
    State(state): State<AppState>,
    Path((session_id, node_id)): Path<(String, String)>,
    Query(query): Query<SubgraphQuery>,
) -> Result<Json<GraphResponse>, ServerError> {
    let key = SessionId::from(session_id.as_str());
    {
        let sessions = state.sessions.read().await;
        let _ = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
    }

    let depth = query.depth.unwrap_or(3);
    let graph = state.graph.clone();
    let target_node_id = NodeId::from(node_id.as_str());
    let (nodes, edges) =
        tokio::task::spawn_blocking(move || graph.subgraph(&target_node_id, depth))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))?
            .map_err(ServerError::Graph)?;

    Ok(Json(GraphResponse { nodes, edges }))
}

/// `GET /api/graph/{session_id}/tasks` — list Task nodes produced by this session.
async fn get_tasks(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let key = SessionId::from(session_id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
        handle.session.id.clone()
    };

    let graph = state.graph.clone();
    let neighbors = tokio::task::spawn_blocking(move || {
        graph.neighbors(
            &session_node_id,
            Some(EdgeType::Produces),
            Direction::Outgoing,
        )
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    let tasks: Vec<GraphNode> = neighbors
        .into_iter()
        .filter(|n| matches!(n.node_type, NodeType::Task(_)))
        .collect();

    Ok(Json(tasks))
}

/// `PATCH /api/graph/{session_id}/tasks/{node_id}` — set task status (manual complete/fail from UI).
async fn patch_session_task_status(
    State(state): State<AppState>,
    Path((session_id, node_id)): Path<(String, String)>,
    Json(req): Json<PatchTaskStatusRequest>,
) -> Result<StatusCode, ServerError> {
    if !matches!(req.status, TaskStatus::Completed | TaskStatus::Failed) {
        return Err(ServerError::BadRequest(
            "status must be \"completed\" or \"failed\"".to_string(),
        ));
    }
    let key = SessionId::from(session_id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
        handle.session.id.clone()
    };
    let task_nid = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    let status = req.status;
    tokio::task::spawn_blocking(move || {
        let (nodes, _) = graph
            .subgraph(&session_node_id, 10)
            .map_err(ServerError::Graph)?;
        if !nodes.iter().any(|n| n.id == task_nid) {
            return Err(ServerError::NotFound(format!(
                "Node {node_id} is not in this session graph (within depth 10)"
            )));
        }
        graph
            .patch_task_status(&task_nid, status)
            .map_err(|e| match e {
                graphirm_graph::GraphError::NotTaskNode(m) => ServerError::BadRequest(m),
                graphirm_graph::GraphError::NodeNotFound(m) => {
                    ServerError::NotFound(format!("Node not found: {m}"))
                }
                other => ServerError::Graph(other),
            })
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(StatusCode::NO_CONTENT)
}

/// `GET /api/graph/{session_id}/knowledge` — list Knowledge nodes produced by this session.
///
/// Knowledge nodes are not linked directly to the agent node. Extraction links them
/// with `DerivedFrom` onto the interaction that triggered them. A compaction summary
/// links with `Summarizes` onto the turns it replaced. Both are incoming on those turns:
///   agent → (Produces, Outgoing) → interaction nodes
///   interaction node → (DerivedFrom or Summarizes, Incoming) → knowledge nodes
async fn get_knowledge(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let key = SessionId::from(session_id.as_str());
    let session_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&key)
            .ok_or_else(|| ServerError::NotFound(format!("Session not found: {session_id}")))?;
        handle.session.id.clone()
    };

    let graph = state.graph.clone();
    let knowledge = tokio::task::spawn_blocking(move || {
        // Hop 1: get all interaction nodes for this session.
        let interaction_nodes = graph.neighbors(
            &session_node_id,
            Some(EdgeType::Produces),
            Direction::Outgoing,
        )?;

        // Hop 2: for each interaction node, find knowledge nodes that derived from it.
        // A node extracted from a user message and its reply links to both, so keep the
        // first copy of each id.
        let mut seen = std::collections::HashSet::new();
        let mut knowledge_nodes: Vec<GraphNode> = Vec::new();
        for node in &interaction_nodes {
            if !matches!(node.node_type, NodeType::Interaction(_)) {
                continue;
            }
            let derived =
                graph.neighbors(&node.id, Some(EdgeType::DerivedFrom), Direction::Incoming)?;
            let summarized =
                graph.neighbors(&node.id, Some(EdgeType::Summarizes), Direction::Incoming)?;
            for k in derived.into_iter().chain(summarized) {
                if matches!(k.node_type, NodeType::Knowledge(_)) && seen.insert(k.id.clone()) {
                    knowledge_nodes.push(k);
                }
            }
        }

        Ok::<_, graphirm_graph::GraphError>(knowledge_nodes)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    Ok(Json(knowledge))
}

// ── HITL endpoints ────────────────────────────────────────────────────────────

/// `POST /api/graph/:session_id/node/:node_id/action`
///
/// Resolves a pending HITL gate for the given node. The agent loop is
/// unblocked and proceeds according to the decision.
async fn node_action(
    State(state): State<AppState>,
    Path((session_id, node_id)): Path<(SessionId, String)>,
    Json(body): Json<NodeActionRequest>,
) -> Result<StatusCode, ServerError> {
    let sessions = state.sessions.read().await;
    let handle = sessions
        .get(&session_id)
        .ok_or_else(|| ServerError::NotFound(format!("session {session_id}")))?;

    let nid = NodeId::from(node_id.as_str());
    let decision = match body.action {
        // Approving runs the original arguments, so changed ones must not be dropped in silence.
        NodeAction::Approve if body.modified_args.is_some() => {
            return Err(ServerError::BadRequest(
                "modified_args needs the action modify".to_string(),
            ));
        }
        NodeAction::Approve => HitlDecision::Approve,
        NodeAction::Reject => {
            let reason = body
                .reason
                .unwrap_or_else(|| "No reason provided".to_string());
            HitlDecision::Reject(reason)
        }
        NodeAction::Modify => {
            let args = body.modified_args.ok_or_else(|| {
                ServerError::BadRequest("modified_args required for modify".to_string())
            })?;
            HitlDecision::Modify(args)
        }
    };

    let resolved = handle.hitl.resolve(&nid, decision).await;
    if resolved {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ServerError::NotFound(format!(
            "No pending gate for node {node_id}"
        )))
    }
}

/// `GET /api/knowledge/{id}` — return one Knowledge node.
async fn get_knowledge_by_id(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
) -> Result<Json<GraphNode>, ServerError> {
    let id = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    let node = tokio::task::spawn_blocking(move || graph.get_node(&id))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(msg) => ServerError::NotFound(msg),
            other => ServerError::Graph(other),
        })?;
    if !matches!(node.node_type, NodeType::Knowledge(_)) {
        return Err(ServerError::BadRequest(format!(
            "node {} is not a Knowledge node",
            node.id.0
        )));
    }
    Ok(Json(node))
}

/// `PATCH /api/knowledge/{id}` — update summary, soft-dismiss, and/or pin/unpin a Knowledge node.
async fn patch_knowledge(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
    Json(req): Json<PatchKnowledgeRequest>,
) -> Result<StatusCode, ServerError> {
    if req.dismissed.is_none() && req.summary.is_none() && req.pinned.is_none() {
        return Err(ServerError::BadRequest(
            "At least one of dismissed, summary, or pinned is required".to_string(),
        ));
    }
    let id = NodeId::from(node_id.as_str());
    let id_for_embed = id.clone();
    let graph = state.graph.clone();
    let dismissed = req.dismissed;
    let summary = req.summary;
    let pinned = req.pinned;
    let reembed_for_semantic = summary.is_some();
    tokio::task::spawn_blocking(move || graph.patch_knowledge(&id, dismissed, summary, pinned))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::NotKnowledgeNode(m) => ServerError::BadRequest(m),
            other => ServerError::Graph(other),
        })?;
    if reembed_for_semantic {
        try_embed_knowledge_for_semantic_search(&state.memory_retriever, &id_for_embed).await;
    }
    Ok(StatusCode::NO_CONTENT)
}

/// `DELETE /api/knowledge/{id}` — permanently delete a Knowledge node and its embedding.
async fn delete_knowledge(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
) -> Result<StatusCode, ServerError> {
    let id = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    let id_chk = id.clone();
    tokio::task::spawn_blocking(move || {
        let node = graph.get_node(&id_chk).map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(msg) => ServerError::NotFound(msg),
            other => ServerError::Graph(other),
        })?;
        if !matches!(node.node_type, NodeType::Knowledge(_)) {
            return Err(ServerError::BadRequest(format!(
                "node {} is not a Knowledge node",
                id_chk.0
            )));
        }
        Ok::<_, ServerError>(())
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))??;

    let graph = state.graph.clone();
    let id_del = id.clone();
    tokio::task::spawn_blocking(move || graph.delete_node(&id_del))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(msg) => ServerError::NotFound(msg),
            other => ServerError::Graph(other),
        })?;

    if let Some(ref retriever) = state.memory_retriever {
        retriever.remove_knowledge_from_index(&id).await;
    }

    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/nodes/{node_id}/approval` — record an approval or rejection on any node.
async fn post_node_approval(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
    Json(body): Json<NodeApprovalRequest>,
) -> Result<(StatusCode, Json<NodeApprovalResponse>), ServerError> {
    // Validate decision
    let edge_type = match body.decision.as_str() {
        "approved" => EdgeType::ApprovedBy,
        "rejected" => EdgeType::RejectedBy,
        other => {
            return Err(ServerError::BadRequest(format!(
                "Invalid decision '{}': must be 'approved' or 'rejected'",
                other
            )));
        }
    };

    // Validate source
    match body.source.as_str() {
        "reviewer" | "maintainer" | "auto" => {}
        other => {
            return Err(ServerError::BadRequest(format!(
                "Invalid source '{}': must be 'reviewer', 'maintainer' or 'auto'",
                other
            )));
        }
    }

    // Validate by (trimmed, 1-100 chars)
    let by = body.by.trim().to_string();
    if by.is_empty() || by.chars().count() > 100 {
        return Err(ServerError::BadRequest(
            "'by' must be between 1 and 100 characters after trimming".to_string(),
        ));
    }

    // Validate note (max 2000 chars)
    if let Some(ref note) = body.note
        && note.chars().count() > 2000
    {
        return Err(ServerError::BadRequest(
            "'note' must be at most 2000 characters".to_string(),
        ));
    }

    let node_id_owned = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    let by_clone = by.clone();
    let source = body.source.clone();
    let note = body.note.clone();

    let result = tokio::task::spawn_blocking(move || -> Result<(String, String), ServerError> {
        // Verify the target node exists
        let _node = graph.get_node(&node_id_owned).map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(msg) => ServerError::NotFound(msg),
            other => ServerError::Graph(other),
        })?;

        // Find or create the approver Agent node
        let approver_name = format!("approver:{}", by_clone);
        let approver_id = {
            let agents = graph.get_agent_nodes().map_err(ServerError::Graph)?;
            let existing: Vec<&GraphNode> = agents
                .iter()
                .filter(|(_, d)| d.name == approver_name)
                .map(|(n, _)| n)
                .collect();
            if let Some(found) = existing.first() {
                found.id.clone()
            } else {
                let agent_node = GraphNode::new(NodeType::Agent(AgentData {
                    name: approver_name,
                    model: "none".to_string(),
                    system_prompt: None,
                    status: "active".to_string(),
                }));
                graph.add_node(agent_node).map_err(ServerError::Graph)?
            }
        };

        // Build metadata
        let metadata = serde_json::json!({
            "decision": body.decision,
            "by": by_clone,
            "source": source,
            "by_source": "caller",
            "note": note,
        });

        // Add the edge
        let edge = GraphEdge {
            id: EdgeId::new(),
            edge_type,
            source: node_id_owned.clone(),
            target: approver_id.clone(),
            weight: 1.0,
            metadata,
            created_at: chrono::Utc::now(),
        };
        let edge_id = graph.add_edge(edge).map_err(ServerError::Graph)?;

        Ok((edge_id.0.clone(), approver_id.0.clone()))
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))??;

    Ok((
        StatusCode::CREATED,
        Json(NodeApprovalResponse {
            edge_id: result.0,
            approver_id: result.1,
        }),
    ))
}

/// `PATCH /api/interactions/{id}/edit` — mark a user interaction as edited (audit trail).
async fn patch_interaction_edit(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
    Json(req): Json<EditInteractionRequest>,
) -> Result<StatusCode, ServerError> {
    let id = NodeId::from(node_id.as_str());
    let original = req.original_content;
    let graph = state.graph.clone();
    tokio::task::spawn_blocking(move || graph.mark_interaction_edited(&id, &original))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::NotInteractionNode(m) => ServerError::BadRequest(m),
            other => ServerError::Graph(other),
        })?;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/interactions/{id}/routing-feedback` — record `wrong` or `keep` on an Interaction.
///
/// Writes `metadata.routing_feedback` only. Does not call the model router.
async fn post_routing_feedback(
    State(state): State<AppState>,
    Path(node_id): Path<String>,
    Json(body): Json<RoutingFeedbackRequest>,
) -> Result<StatusCode, ServerError> {
    let verdict = match body.verdict.as_str() {
        "wrong" | "keep" => body.verdict,
        _ => {
            return Err(ServerError::BadRequest(
                "verdict must be \"wrong\" or \"keep\"".to_string(),
            ));
        }
    };
    let id = NodeId::from(node_id.as_str());
    let graph = state.graph.clone();
    tokio::task::spawn_blocking(move || {
        let mut node = graph.get_node(&id).map_err(|e| match e {
            graphirm_graph::GraphError::NodeNotFound(msg) => ServerError::NotFound(msg),
            other => ServerError::Graph(other),
        })?;
        if !matches!(node.node_type, NodeType::Interaction(_)) {
            return Err(ServerError::BadRequest(format!(
                "node {} is not an Interaction node",
                id.0
            )));
        }
        match node.metadata.as_object_mut() {
            Some(map) => {
                map.insert(
                    "routing_feedback".to_string(),
                    serde_json::Value::String(verdict),
                );
            }
            None => {
                node.metadata = serde_json::json!({ "routing_feedback": verdict });
            }
        }
        graph.update_node(&id, node).map_err(ServerError::Graph)?;
        Ok::<_, ServerError>(())
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/graph/{session_id}/annotate` — create a user annotation Knowledge node.
///
/// Stores the node in the graph associated with the session's agent node via a `RelatesTo` edge.
/// The optional `position` field is persisted in node metadata for canvas layout.
async fn create_annotation(
    State(state): State<AppState>,
    Path(session_id): Path<SessionId>,
    Json(body): Json<AnnotationRequest>,
) -> Result<Json<GraphNode>, ServerError> {
    use graphirm_graph::KnowledgeData;

    // Verify session exists and get its agent node ID.
    let agent_node_id = {
        let sessions = state.sessions.read().await;
        let handle = sessions
            .get(&session_id)
            .ok_or_else(|| ServerError::NotFound(format!("session {session_id}")))?;
        handle.session.id.clone()
    };

    let optional_relates_to = body.relates_to.clone();

    let mut metadata = serde_json::Map::new();
    if let Some(pos) = &body.position {
        metadata.insert("position_x".to_string(), serde_json::json!(pos.x));
        metadata.insert("position_y".to_string(), serde_json::json!(pos.y));
    }
    metadata.insert("source".to_string(), serde_json::json!("user-annotation"));

    let annotation_node = GraphNode::new(NodeType::Knowledge(KnowledgeData {
        entity: body.entity,
        entity_type: body.entity_type,
        summary: body.summary,
        confidence: 1.0,
    }));
    let annotation_node = GraphNode {
        metadata: serde_json::Value::Object(metadata),
        ..annotation_node
    };

    let graph = state.graph.clone();
    let node_to_store = annotation_node.clone();
    let annotation_id = tokio::task::spawn_blocking(move || graph.add_node(node_to_store))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Graph)?;

    // Link annotation to the session's agent node via RelatesTo.
    let edge = GraphEdge::new(EdgeType::RelatesTo, agent_node_id, annotation_id.clone());
    let graph = state.graph.clone();
    tokio::task::spawn_blocking(move || graph.add_edge(edge))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Graph)?;

    if let Some(rel) = optional_relates_to.as_ref() {
        let rel_id = NodeId::from(rel.as_str());
        let from = annotation_id.clone();
        let graph = state.graph.clone();
        let tool_edge = GraphEdge::new(EdgeType::RelatesTo, from, rel_id);
        tokio::task::spawn_blocking(move || graph.add_edge(tool_edge))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))?
            .map_err(ServerError::Graph)?;
    }

    // Return the created node.
    let annotation_id_for_embed = annotation_id.clone();
    let graph = state.graph.clone();
    let node = tokio::task::spawn_blocking(move || graph.get_node(&annotation_id))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|_| ServerError::Internal("Node vanished after insert".to_string()))?;

    try_embed_knowledge_for_semantic_search(&state.memory_retriever, &annotation_id_for_embed)
        .await;

    Ok(Json(node))
}

/// `POST /api/knowledge` — create a global Knowledge node directly via the API.
///
/// Unlike `create_annotation`, this endpoint is NOT session-scoped. It creates
/// knowledge nodes that exist independently of any session. When the server has an embedding
/// backend configured, the node is indexed for semantic `graph_query` immediately.
async fn create_knowledge(
    State(state): State<AppState>,
    Json(body): Json<CreateKnowledgeRequest>,
) -> Result<Json<GraphNode>, ServerError> {
    use graphirm_graph::KnowledgeData;

    let mut metadata = serde_json::Map::new();
    if body.pinned {
        metadata.insert("pinned".to_string(), serde_json::json!(true));
    }
    if let Some(sid) = &body.session_id {
        metadata.insert("session_id".to_string(), serde_json::json!(sid));
    }

    let knowledge_node = GraphNode::new(NodeType::Knowledge(KnowledgeData {
        entity: body.entity,
        entity_type: body.entity_type,
        summary: body.summary,
        confidence: body.confidence.unwrap_or(1.0),
    }));
    let knowledge_node = GraphNode {
        metadata: serde_json::Value::Object(metadata),
        ..knowledge_node
    };

    let graph = state.graph.clone();
    let node_to_store = knowledge_node.clone();
    let knowledge_id = tokio::task::spawn_blocking(move || graph.add_node(node_to_store))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Graph)?;

    // Return the created node by fetching it back.
    let knowledge_id_for_embed = knowledge_id.clone();
    let graph = state.graph.clone();
    let node = tokio::task::spawn_blocking(move || graph.get_node(&knowledge_id))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|_| ServerError::Internal("Node vanished after insert".to_string()))?;

    try_embed_knowledge_for_semantic_search(&state.memory_retriever, &knowledge_id_for_embed).await;

    Ok(Json(node))
}

/// `GET /api/knowledge/pinned` — return all pinned Knowledge nodes.
///
/// These are global rules/conventions that should always surface regardless of recency.
/// Uses `GraphStore::list_pinned_knowledge(limit)` to fetch from the database.
async fn list_pinned_knowledge(
    State(state): State<AppState>,
    Query(query): Query<PinnedKnowledgeQuery>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let graph = state.graph.clone();
    let nodes = tokio::task::spawn_blocking(move || graph.list_pinned_knowledge(query.limit))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(ServerError::Graph)?;

    Ok(Json(nodes))
}

/// `GET /api/knowledge/search?q=...&entity_type=...&limit=...` — keyword search over Knowledge nodes.
///
/// Case-insensitive substring match on entity, entity_type and summary, newest first
/// (`GraphStore::search_knowledge`). Not semantic. A blank `q` is a 400; `limit` is capped at
/// [`crate::types::MAX_SEARCH_LIMIT`].
async fn search_knowledge(
    State(state): State<AppState>,
    Query(query): Query<SearchKnowledgeQuery>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let q = query.q.trim().to_string();
    if q.is_empty() {
        return Err(ServerError::BadRequest("q must not be blank".to_string()));
    }
    let limit = query.limit.min(crate::types::MAX_SEARCH_LIMIT);
    let entity_type = query.entity_type;

    let graph = state.graph.clone();
    let nodes = tokio::task::spawn_blocking(move || {
        graph.search_knowledge(&q, entity_type.as_deref(), None, limit)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    Ok(Json(nodes))
}

/// `GET /api/pieces/search?q=...&kind=...&limit=...` — keyword search over reply pieces.
///
/// Reply pieces are the `reply_part` (text = heading) and `reply_line` (text = line) Content
/// nodes. Case-insensitive substring match on the text, newest first
/// (`GraphStore::search_reply_pieces`). Only parts carry a kind, so `kind` matches a part's own
/// kind or, for a line, the kind of the part that contains it. A blank `q` is a 400; `limit` is
/// capped at [`crate::types::MAX_SEARCH_LIMIT`]. Same API-key treatment as every other route.
async fn search_pieces(
    State(state): State<AppState>,
    Query(query): Query<crate::types::SearchPiecesQuery>,
) -> Result<Json<Vec<crate::types::PieceSearchResult>>, ServerError> {
    let q = query.q.trim().to_string();
    if q.is_empty() {
        return Err(ServerError::BadRequest("q must not be blank".to_string()));
    }
    let limit = query.limit.min(crate::types::MAX_SEARCH_LIMIT);
    let kind = query.kind;

    let graph = state.graph.clone();
    let hits =
        tokio::task::spawn_blocking(move || graph.search_reply_pieces(&q, kind.as_deref(), limit))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))?
            .map_err(ServerError::Graph)?;

    let results = hits
        .into_iter()
        .filter_map(|hit| {
            let NodeType::Content(cd) = hit.node.node_type else {
                return None;
            };
            Some(crate::types::PieceSearchResult {
                id: hit.node.id.0,
                content_type: cd.content_type,
                kind: hit.kind,
                text: cd.body,
                reply_id: hit.reply_id.map(|r| r.0),
                created_at: hit.node.created_at,
            })
        })
        .collect();
    Ok(Json(results))
}

/// `GET /api/knowledge/list?limit=...` — every Knowledge node, newest first, session-independent.
///
/// Only Knowledge nodes (not interactions, tasks or other types). `limit` defaults to 1000 and is
/// capped at [`crate::types::MAX_LIST_LIMIT`]. Same path and shape as the `codeporate-patches`
/// fork's route, which Codeporate calls, but limited to notes.
async fn list_knowledge(
    State(state): State<AppState>,
    Query(query): Query<ListKnowledgeQuery>,
) -> Result<Json<Vec<GraphNode>>, ServerError> {
    let limit = crate::types::list_limit(query.limit);
    let graph = state.graph.clone();
    let nodes = tokio::task::spawn_blocking(move || {
        graph.list_nodes_by_type("knowledge", None, None, limit)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?
    .map_err(ServerError::Graph)?;

    Ok(Json(nodes))
}

/// `PATCH /api/sessions/:id/turns/:turn_id/rating` — store a 1–5 user rating on an Interaction node.
async fn rate_turn(
    State(state): State<AppState>,
    Path((_session_id, turn_id)): Path<(String, String)>,
    Json(body): Json<RateTurnRequest>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    if body.rating == 0 || body.rating > 5 {
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    let graph = state.graph.clone();
    let node_id = NodeId(turn_id.clone());
    tokio::task::spawn_blocking(move || {
        let mut node = graph
            .get_node(&node_id)
            .map_err(|_| StatusCode::NOT_FOUND)?;
        if let serde_json::Value::Object(ref mut map) = node.metadata {
            map.insert("user_rating".to_string(), serde_json::json!(body.rating));
        }
        graph
            .update_node(&node_id, node)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        Ok::<_, StatusCode>(())
    })
    .await
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)??;

    Ok(Json(serde_json::json!({ "ok": true })))
}

/// `GET /api/sessions/{id}/context-report` — graph context utilisation summary for a session.
async fn context_report_handler(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
) -> Result<Json<ContextReportRow>, ServerError> {
    let graph = state.graph.clone();
    let sid = session_id.clone();
    let row = tokio::task::spawn_blocking(move || build_context_report(&graph, &sid))
        .await
        .map_err(|e| ServerError::Internal(e.to_string()))?
        .map_err(|e| ServerError::Internal(e.to_string()))?;
    Ok(Json(row))
}

fn build_context_report(
    graph: &graphirm_graph::GraphStore,
    session_id: &str,
) -> Result<ContextReportRow, graphirm_graph::GraphError> {
    use graphirm_agent::ContextStats;
    let nodes = graph.get_session_interactions(session_id)?;
    let mut total = ContextStats::default();
    let mut count = 0usize;
    let mut compaction = 0usize;
    let mut briefing = 0usize;
    for node in &nodes {
        if let Some(v) = node.metadata.get("context_stats")
            && let Ok(s) = serde_json::from_value::<ContextStats>(v.clone())
        {
            total.knowledge_count += s.knowledge_count;
            total.cross_session_links_count += s.cross_session_links_count;
            total.pinned_conventions_count += s.pinned_conventions_count;
            total.graph_token_percentage += s.graph_token_percentage;
            if s.compaction_triggered {
                compaction += 1;
            }
            if s.repo_briefing_included {
                briefing += 1;
            }
            count += 1;
        }
    }
    let n = count.max(1) as f64;
    Ok(ContextReportRow {
        session_id: session_id.to_string(),
        turns_with_stats: count,
        avg_knowledge_count: total.knowledge_count as f64 / n,
        avg_graph_token_pct: total.graph_token_percentage / n,
        avg_pinned_count: total.pinned_conventions_count as f64 / n,
        avg_cross_session_links: total.cross_session_links_count as f64 / n,
        compaction_triggered_count: compaction,
        briefing_included_count: briefing,
    })
}

/// `GET /api/routing/report` — aggregate per-strategy routing statistics across all sessions.
async fn routing_report(State(state): State<AppState>) -> Json<Vec<StrategyReport>> {
    let graph = state.graph.clone();
    let reports = tokio::task::spawn_blocking(move || build_routing_report(&graph))
        .await
        .unwrap_or_default();
    Json(reports)
}

async fn trace_analysis_report(
    State(state): State<AppState>,
    Query(params): Query<TraceAnalysisQuery>,
) -> Result<Json<graphirm_agent::trace_analysis::TraceReport>, ServerError> {
    let graph = state.graph.clone();
    let max = params.max_sessions;
    let report = tokio::task::spawn_blocking(move || {
        graphirm_agent::trace_analysis::build_trace_report(&graph, max)
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))?;
    Ok(Json(report))
}

/// Query all Interaction nodes, group by `routing_strategy` metadata, and aggregate stats.
fn build_routing_report(graph: &graphirm_graph::GraphStore) -> Vec<StrategyReport> {
    use std::collections::HashMap;

    let nodes = match graph.list_nodes_by_type("interaction", None, None, 10_000) {
        Ok(nodes) => nodes,
        Err(_) => return vec![],
    };

    /// (turn_count, input_tokens, output_tokens, latency_ms, tool_errors, ratings, wrong, keep)
    type Bucket = (u32, u64, u64, u64, u32, Vec<f64>, u32, u32);
    let mut groups: HashMap<String, Bucket> = HashMap::new();

    for node in &nodes {
        let meta = &node.metadata;
        let strategy = match meta.get("routing_strategy").and_then(|v| v.as_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let input = meta
            .get("usage_input")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output = meta
            .get("usage_output")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let latency = meta
            .get("routing_decision_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let has_error = meta
            .get("tool_errors")
            .and_then(|v| v.as_u64())
            .map(|e| e > 0)
            .unwrap_or(false);
        let rating = meta.get("user_rating").and_then(|v| v.as_f64());
        let feedback = meta.get("routing_feedback").and_then(|v| v.as_str());

        let entry = groups
            .entry(strategy)
            .or_insert((0, 0, 0, 0, 0, vec![], 0, 0));
        entry.0 += 1;
        entry.1 += input;
        entry.2 += output;
        entry.3 += latency;
        if has_error {
            entry.4 += 1;
        }
        if let Some(r) = rating {
            entry.5.push(r);
        }
        match feedback {
            Some("wrong") => entry.6 += 1,
            Some("keep") => entry.7 += 1,
            _ => {}
        }
    }

    let mut reports: Vec<StrategyReport> = groups
        .into_iter()
        .map(
            |(
                strategy_name,
                (count, input, output, latency, errors, ratings, wrong_count, keep_count),
            )| {
                let n = count as f64;
                let avg_user_rating = if ratings.is_empty() {
                    None
                } else {
                    Some(ratings.iter().sum::<f64>() / ratings.len() as f64)
                };
                StrategyReport {
                    strategy_name,
                    turn_count: count,
                    avg_input_tokens: input as f64 / n,
                    avg_output_tokens: output as f64 / n,
                    avg_latency_ms: latency as f64 / n,
                    error_rate: errors as f64 / n,
                    avg_user_rating,
                    wrong_count,
                    keep_count,
                }
            },
        )
        .collect();
    reports.sort_by_key(|a| std::cmp::Reverse(a.turn_count));
    reports
}

/// `POST /api/sessions/:id/pause`
async fn pause_session(
    State(state): State<AppState>,
    Path(session_id): Path<SessionId>,
) -> Result<StatusCode, ServerError> {
    let sessions = state.sessions.read().await;
    let handle = sessions
        .get(&session_id)
        .ok_or_else(|| ServerError::NotFound(format!("session {session_id}")))?;
    handle.hitl.set_paused(true);
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/sessions/:id/resume`
async fn resume_session(
    State(state): State<AppState>,
    Path(session_id): Path<SessionId>,
) -> Result<StatusCode, ServerError> {
    let sessions = state.sessions.read().await;
    let handle = sessions
        .get(&session_id)
        .ok_or_else(|| ServerError::NotFound(format!("session {session_id}")))?;
    // Resolve the gate first so the agent loop unblocks before it sees
    // is_paused() == false. This prevents the TOCTOU window where set_paused(false)
    // fires between the while-condition check and hitl.gate(), leaving an
    // unresolvable receiver.
    let session_node_id = NodeId::from(handle.session.id.0.as_str());
    handle
        .hitl
        .resolve(&session_node_id, HitlDecision::Approve)
        .await;
    handle.hitl.set_paused(false);
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/sessions/{id}/auto-approve` — toggle auto-approve mode for destructive tools.
///
/// Request body: `{ "enabled": true }` or `{ "enabled": false }`.
/// When enabled, the agent loop skips HITL gating and approves all tool calls automatically.
async fn toggle_auto_approve(
    State(state): State<AppState>,
    Path(session_id): Path<SessionId>,
    Json(body): Json<AutoApproveRequest>,
) -> Result<StatusCode, ServerError> {
    let sessions = state.sessions.read().await;
    let handle = sessions
        .get(&session_id)
        .ok_or_else(|| ServerError::NotFound(format!("session {session_id}")))?;
    handle.hitl.set_auto_approve(body.enabled);
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/import` — merge a Pi job's graph database into the served graph.
///
/// Body is the raw SQLite file bytes (max 200 MB). Writes to a temp file, calls
/// [`GraphStore::import_from`], deletes the temp file, and returns import counts.
async fn import_handler(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Result<Json<ImportCountsResponse>, ServerError> {
    if body.is_empty() {
        return Err(ServerError::BadRequest("Empty body".to_string()));
    }

    let file_name = format!("graphirm_import_{}.db", uuid::Uuid::new_v4());
    let temp_path = std::env::temp_dir().join(file_name);

    tokio::fs::write(&temp_path, &body)
        .await
        .map_err(|e| ServerError::Internal(format!("Failed to write temp file: {e}")))?;

    let graph = state.graph.clone();
    let path = temp_path.clone();
    let import_result = tokio::task::spawn_blocking(move || graph.import_from(&path)).await;

    // Always clean up the temp file and any SQLite side files next to it
    let _ = tokio::fs::remove_file(&temp_path).await;
    for ext in ["-wal", "-shm", "-journal"] {
        let mut side = temp_path.clone().into_os_string();
        side.push(ext);
        let _ = tokio::fs::remove_file(side).await;
    }

    let counts = import_result
        .map_err(|e| ServerError::Internal(format!("Join error: {e}")))?
        .map_err(|e| match e {
            graphirm_graph::GraphError::InvalidImport(msg) => {
                ServerError::BadRequest(format!("Invalid database file: {msg}"))
            }
            other => ServerError::Graph(other),
        })?;

    Ok(Json(ImportCountsResponse {
        nodes_added: counts.nodes_added,
        nodes_skipped: counts.nodes_skipped,
        edges_added: counts.edges_added,
        edges_skipped: counts.edges_skipped,
    }))
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn session_workspace_path(config: &graphirm_agent::AgentConfig) -> Option<String> {
    config
        .workspace_dir
        .as_ref()
        .map(|p| p.display().to_string())
}

async fn session_handle_to_response(id: &str, handle: &SessionHandle) -> SessionResponse {
    let name = handle
        .display_name
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    SessionResponse {
        id: id.to_string(),
        name: name.clone(),
        agent: name,
        model: handle.session.agent_config.model.clone(),
        created_at: handle.created_at,
        status: handle.status,
        workspace: handle.session.agent_config.workspace_name.clone(),
        workspace_path: session_workspace_path(&handle.session.agent_config),
        tokens_used: handle.session.llm_tokens_used(),
        max_session_tokens: handle.session.agent_config.max_session_tokens,
        auto_approve: handle.hitl.is_auto_approve(),
        pending_approval: handle.hitl.pending_approval().await,
    }
}

/// Map an [`AgentEvent`] to an [`SseEvent`] for broadcast to connected clients.
fn agent_event_to_sse(session_id: &str, event: &graphirm_agent::AgentEvent) -> SseEvent {
    use graphirm_agent::AgentEvent;

    let (event_type, data) = match event {
        AgentEvent::AgentStart { agent_id } => (
            SseEventType::AgentStart,
            serde_json::json!({ "agent_id": agent_id.to_string() }),
        ),
        AgentEvent::AgentEnd { agent_id, node_ids } => (
            SseEventType::AgentEnd,
            serde_json::json!({
                "agent_id": agent_id.to_string(),
                "node_count": node_ids.len(),
            }),
        ),
        AgentEvent::TurnStart { turn_index } => (
            SseEventType::TurnStart,
            serde_json::json!({ "turn_index": turn_index }),
        ),
        AgentEvent::TurnEnd {
            response_id,
            tool_result_ids,
        } => (
            SseEventType::TurnEnd,
            serde_json::json!({
                "response_id": response_id.to_string(),
                "tool_result_count": tool_result_ids.len(),
            }),
        ),
        AgentEvent::MessageStart { node_id } => (
            SseEventType::MessageStart,
            serde_json::json!({ "node_id": node_id.to_string() }),
        ),
        AgentEvent::MessageDelta { node_id, delta } => {
            let text = match delta {
                graphirm_llm::StreamEvent::TextDelta(t) => t.clone(),
                _ => String::new(),
            };
            (
                SseEventType::MessageDelta,
                serde_json::json!({ "node_id": node_id.to_string(), "text": text }),
            )
        }
        AgentEvent::MessageEnd { node_id } => (
            SseEventType::MessageEnd,
            serde_json::json!({ "node_id": node_id.to_string() }),
        ),
        AgentEvent::ToolStart {
            response_node_id,
            call_id,
            tool_name,
        } => (
            SseEventType::ToolStart,
            serde_json::json!({
                "response_node_id": response_node_id.to_string(),
                "call_id": call_id,
                "tool_name": tool_name,
            }),
        ),
        AgentEvent::ToolEnd { node_id, is_error } => (
            SseEventType::ToolEnd,
            serde_json::json!({
                "node_id": node_id.to_string(),
                "is_error": is_error,
            }),
        ),
        AgentEvent::GraphUpdate {
            node_id,
            patch_nodes,
            recent_edges,
            ..
        } => (
            SseEventType::GraphUpdate,
            serde_json::json!({
                "node_id": node_id.to_string(),
                "nodes": patch_nodes,
                "edges": recent_edges,
            }),
        ),
        AgentEvent::AwaitingApproval {
            node_id,
            tool_name,
            arguments,
            is_pause,
            hitl_judge,
        } => {
            let mut data = serde_json::json!({
                "node_id": node_id.to_string(),
                "tool_name": tool_name,
                "arguments": arguments,
                "is_pause": is_pause,
            });
            if let Some(judge) = hitl_judge {
                data["hitl_judge"] = judge.clone();
            }
            (SseEventType::AwaitingApproval, data)
        }
        _ => (
            SseEventType::Heartbeat,
            serde_json::json!({ "debug": format!("{event:?}") }),
        ),
    };

    SseEvent {
        session_id: SessionId::from(session_id),
        event_type,
        data,
    }
}

// ── Test helpers ──────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::collections::HashMap;
    use std::sync::Arc;

    use tokio::sync::{RwLock, broadcast};

    use graphirm_agent::AgentConfig;
    use graphirm_graph::GraphStore;
    use graphirm_llm::MockProvider;

    use crate::state::{AppState, next_test_rate_limit_shard};
    use crate::types::SseEvent;

    /// Build a minimal [`AppState`] backed by an in-memory graph and a noop LLM.
    pub fn test_app_state() -> AppState {
        let graph = Arc::new(GraphStore::open_memory().unwrap());
        let (event_tx, _) = broadcast::channel::<SseEvent>(256);

        AppState {
            graph,
            llm: Arc::new(MockProvider::fixed("noop")),
            tools: Arc::new(graphirm_tools::ToolRegistry::new()),
            event_tx,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            default_config: AgentConfig::default(),
            memory_retriever: None,
            web_dir: None,
            api_key: String::new(),
            allowed_origins: vec![],
            rate_limit_shard: next_test_rate_limit_shard(),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::test_helpers::test_app_state;
    use super::*;
    use axum::body::Body;
    use http::Request;
    use tower::ServiceExt;

    use crate::types::SessionResponse;

    // ── Health ────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_health_returns_ok() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let health: HealthResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(health.status, "ok");
        assert!(!health.version.is_empty());
    }

    #[tokio::test]
    async fn test_health_ok_without_bearer_when_api_key_configured() {
        let mut state = test_app_state();
        state.api_key = "secret".to_string();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_sessions_401_without_bearer_when_api_key_configured() {
        let mut state = test_app_state();
        state.api_key = "secret".to_string();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/sessions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_sessions_ok_with_bearer_when_api_key_configured() {
        let mut state = test_app_state();
        state.api_key = "secret".to_string();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/sessions")
                    .header("Authorization", "Bearer secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_unknown_route_returns_404() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/nonexistent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    // ── Session CRUD ──────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_create_session() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"agent": "coder", "model": "gpt-4o"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(session.agent, "coder");
        assert_eq!(session.model, "gpt-4o");
        assert_eq!(session.status, SessionStatus::Idle);
        assert!(!session.id.is_empty());
    }

    async fn create_session_with(state: &AppState, body: &str) -> axum::response::Response {
        create_router(state.clone())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    /// The created session's config and its Agent node's `reply_pieces` flag.
    async fn reply_format_of(
        state: &AppState,
        response: axum::response::Response,
    ) -> (AgentConfig, serde_json::Value) {
        assert_eq!(response.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        let sessions = state.sessions.read().await;
        let handle = &sessions[&SessionId::from(session.id.as_str())];
        let node = state.graph.get_node(&handle.session.id).unwrap();
        (
            handle.session.agent_config.clone(),
            node.metadata["reply_pieces"].clone(),
        )
    }

    #[tokio::test]
    async fn test_create_session_enable_reply_pieces() {
        let state = test_app_state();
        let response = create_session_with(&state, r#"{"enable_reply_pieces": true}"#).await;
        let (config, flag) = reply_format_of(&state, response).await;
        assert!(config.reply_pieces_enabled());
        assert!(config.segments.is_none());
        assert_eq!(flag, serde_json::json!(true));

        let response = create_session_with(&state, r#"{}"#).await;
        let (config, flag) = reply_format_of(&state, response).await;
        assert!(!config.reply_pieces_enabled());
        assert_eq!(flag, serde_json::json!(false));
    }

    #[tokio::test]
    async fn test_create_session_reply_pieces_off_or_segments_on_a_pieces_server() {
        let mut state = test_app_state();
        state.default_config.set_reply_pieces(true);

        let response = create_session_with(&state, r#"{}"#).await;
        assert!(
            reply_format_of(&state, response)
                .await
                .0
                .reply_pieces_enabled()
        );

        let response = create_session_with(&state, r#"{"enable_reply_pieces": false}"#).await;
        let (config, flag) = reply_format_of(&state, response).await;
        assert!(!config.reply_pieces_enabled());
        assert_eq!(flag, serde_json::json!(false));

        let response = create_session_with(&state, r#"{"enable_segments": true}"#).await;
        let (config, _) = reply_format_of(&state, response).await;
        assert!(!config.reply_pieces_enabled());
        assert!(config.segments.as_ref().is_some_and(|s| s.enabled));
    }

    #[tokio::test]
    async fn test_create_session_rejects_reply_pieces_with_segments() {
        let state = test_app_state();
        let response = create_session_with(
            &state,
            r#"{"enable_reply_pieces": true, "enable_segments": true}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(state.sessions.read().await.is_empty());
    }

    #[tokio::test]
    async fn test_create_session_defaults() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(session.agent, "graphirm");
    }

    #[tokio::test]
    async fn test_create_session_strips_provider_prefix() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model": "mock/gpt-4o"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(session.model, "gpt-4o");
    }

    #[tokio::test]
    async fn test_create_session_keeps_model_without_prefix() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model": "gpt-4o"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(session.model, "gpt-4o");
    }

    #[tokio::test]
    async fn test_create_session_keeps_deepseek_x_without_prefix() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model": "deepseek/x"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let session: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(session.model, "deepseek/x");
    }

    #[tokio::test]
    async fn test_get_session() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create first
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Then fetch by ID
        let get_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{}", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(get_resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(get_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let fetched: SessionResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(fetched.id, created.id);
    }

    #[tokio::test]
    async fn test_get_nonexistent_session_returns_404() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/sessions/nonexistent-id")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_list_sessions() {
        let state = test_app_state();
        let app = create_router(state.clone());

        for _ in 0..2 {
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/sessions")
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
        }

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/sessions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sessions: Vec<SessionResponse> = serde_json::from_slice(&body).unwrap();
        assert_eq!(sessions.len(), 2);
    }

    #[tokio::test]
    async fn test_delete_session() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Delete
        let del_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/sessions/{}", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);

        // Verify gone
        let get_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{}", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_resp.status(), StatusCode::NOT_FOUND);
    }

    // ── Prompt ────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_prompt_returns_202() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create a session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Submit prompt
        let prompt_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/prompt", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"content": "Hello!"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(prompt_resp.status(), StatusCode::ACCEPTED);

        // Give background task time to complete
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        let sessions = state.sessions.read().await;
        let key = SessionId::from(created.id.as_str());
        let handle = sessions.get(&key).unwrap();
        assert!(
            handle.status == SessionStatus::Running || handle.status == SessionStatus::Completed,
            "Expected Running or Completed, got {:?}",
            handle.status
        );
    }

    #[tokio::test]
    async fn test_prompt_while_running_returns_400() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Manually set session status to Running to simulate an in-progress agent
        {
            let key = SessionId::from(created.id.as_str());
            let mut sessions = state.sessions.write().await;
            if let Some(h) = sessions.get_mut(&key) {
                h.status = SessionStatus::Running;
            }
        }

        // Second prompt should be rejected with 400
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/prompt", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"content": "Double prompt"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_prompt_nonexistent_session_returns_404() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions/nonexistent/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"content": "Hello"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    // ── Abort ─────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_abort_running_session() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Start agent
        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/prompt", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"content": "Do something"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        // Abort
        let abort_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/abort", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(abort_resp.status(), StatusCode::NO_CONTENT);

        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        let sessions = state.sessions.read().await;
        let key = SessionId::from(created.id.as_str());
        let handle = sessions.get(&key).unwrap();
        assert!(handle.signal.is_cancelled());
    }

    #[tokio::test]
    async fn test_abort_nonexistent_session_returns_404() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions/nonexistent/abort")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    // ── Messages & children ───────────────────────────────────────────────────

    #[tokio::test]
    async fn test_get_messages_empty_session() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let msg_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{}/messages", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(msg_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(msg_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let messages: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert!(messages.is_empty());
    }

    #[tokio::test]
    async fn test_get_messages_with_prompt() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/prompt", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"content": "Hello!"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        let msg_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{}/messages", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(msg_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(msg_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let messages: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert!(!messages.is_empty());
    }

    #[tokio::test]
    async fn test_get_children_returns_empty_list() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/sessions/{}/children", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let children: Vec<SessionResponse> = serde_json::from_slice(&body).unwrap();
        assert!(children.is_empty());
    }

    // ── SSE ───────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_sse_endpoint_returns_event_stream_content_type() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let result = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            app.oneshot(
                Request::builder()
                    .uri("/api/events")
                    .body(Body::empty())
                    .unwrap(),
            ),
        )
        .await;

        match result {
            Ok(Ok(response)) => {
                assert_eq!(response.status(), StatusCode::OK);
                let content_type = response
                    .headers()
                    .get("content-type")
                    .unwrap()
                    .to_str()
                    .unwrap();
                assert!(
                    content_type.contains("text/event-stream"),
                    "Expected text/event-stream, got: {content_type}"
                );
            }
            Ok(Err(e)) => panic!("Request error: {e}"),
            Err(_) => { /* timeout is acceptable for long-lived SSE connections */ }
        }
    }

    // ── CORS ──────────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_cors_headers_present() {
        let mut state = test_app_state();
        state.allowed_origins = vec!["http://localhost:3001".to_string()];
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .method("OPTIONS")
                    .uri("/api/health")
                    .header("origin", "http://localhost:3001")
                    .header("access-control-request-method", "GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert!(
            response.status() == StatusCode::OK || response.status() == StatusCode::NO_CONTENT,
            "Expected 200 or 204 for CORS preflight, got: {}",
            response.status()
        );

        let headers = response.headers();
        assert!(
            headers.contains_key("access-control-allow-origin"),
            "Missing access-control-allow-origin header"
        );
    }

    // ── Graph queries ─────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_get_session_graph() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let graph_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(graph_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(graph_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let graph: crate::types::GraphResponse = serde_json::from_slice(&body).unwrap();
        assert!(!graph.nodes.is_empty());
    }

    #[tokio::test]
    async fn test_get_graph_node() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let sessions = state.sessions.read().await;
        let agent_node_id = sessions
            .get(&SessionId::from(created.id.as_str()))
            .unwrap()
            .session
            .id
            .to_string();
        drop(sessions);

        let node_resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}/node/{}", created.id, agent_node_id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(node_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_get_graph_node_not_found() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}/node/nonexistent", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_subgraph() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let sessions = state.sessions.read().await;
        let agent_node_id = sessions
            .get(&SessionId::from(created.id.as_str()))
            .unwrap()
            .session
            .id
            .to_string();
        drop(sessions);

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!(
                        "/api/graph/{}/subgraph/{}?depth=2",
                        created.id, agent_node_id
                    ))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let graph: crate::types::GraphResponse = serde_json::from_slice(&body).unwrap();
        assert!(!graph.nodes.is_empty());
    }

    #[tokio::test]
    async fn test_get_tasks_empty() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}/tasks", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let tasks: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert!(tasks.is_empty());
    }

    #[tokio::test]
    async fn test_patch_task_status_success() {
        use graphirm_graph::{GraphEdge, GraphNode, NodeType, TaskData, TaskStatus};

        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let agent_id = {
            let sessions = state.sessions.read().await;
            sessions
                .get(&SessionId::from(created.id.as_str()))
                .unwrap()
                .session
                .id
                .clone()
        };

        let task = GraphNode::new(NodeType::Task(TaskData {
            title: "Do work".to_string(),
            description: "desc".to_string(),
            status: TaskStatus::Pending,
            priority: None,
        }));
        let task_id = task.id.clone();
        state.graph.add_node(task).unwrap();
        state
            .graph
            .add_edge(GraphEdge::new(
                EdgeType::Produces,
                agent_id,
                task_id.clone(),
            ))
            .unwrap();

        let patch = app
            .oneshot(
                Request::builder()
                    .method("PATCH")
                    .uri(format!("/api/graph/{}/tasks/{}", created.id, task_id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"status":"completed"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(patch.status(), StatusCode::NO_CONTENT);

        let n = state.graph.get_node(&task_id).unwrap();
        match &n.node_type {
            NodeType::Task(d) => assert_eq!(d.status, TaskStatus::Completed),
            _ => panic!("expected Task"),
        }
    }

    #[tokio::test]
    async fn test_patch_task_status_rejects_pending_status() {
        let state = test_app_state();
        let app = create_router(state.clone());
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let resp = app
            .oneshot(
                Request::builder()
                    .method("PATCH")
                    .uri(format!(
                        "/api/graph/{}/tasks/{}",
                        created.id,
                        uuid::Uuid::new_v4()
                    ))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"status":"pending"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // ── HITL pause / resume ───────────────────────────────────────────────────

    #[tokio::test]
    async fn test_pause_endpoint_sets_paused_flag() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create a session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // POST /api/sessions/:id/pause
        let pause_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/pause", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(pause_resp.status(), StatusCode::NO_CONTENT);

        let sessions = state.sessions.read().await;
        let key = SessionId::from(created.id.as_str());
        let handle = sessions.get(&key).unwrap();
        assert!(handle.hitl.is_paused());
    }

    #[tokio::test]
    async fn test_resume_endpoint_clears_paused_flag() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create a session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Set paused=true directly
        {
            let sessions = state.sessions.read().await;
            let key = SessionId::from(created.id.as_str());
            sessions.get(&key).unwrap().hitl.set_paused(true);
        }

        // POST /api/sessions/:id/resume
        let resume_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/sessions/{}/resume", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resume_resp.status(), StatusCode::NO_CONTENT);

        let sessions = state.sessions.read().await;
        let key = SessionId::from(created.id.as_str());
        let handle = sessions.get(&key).unwrap();
        assert!(!handle.hitl.is_paused());
    }

    #[tokio::test]
    async fn test_node_action_approve_returns_204() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create a session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // Register a pending gate for node "n1" before the handler calls resolve().
        let rx = {
            let sessions = state.sessions.read().await;
            let key = SessionId::from(created.id.as_str());
            let request = graphirm_agent::PendingApproval {
                node_id: "n1".to_string(),
                tool_name: "bash".to_string(),
                arguments: serde_json::json!({}),
                is_pause: false,
                hitl_judge: None,
            };
            sessions.get(&key).unwrap().hitl.gate(request).await
        };

        // POST approve action
        let action_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/graph/{}/node/n1/action", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"approve"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(action_resp.status(), StatusCode::NO_CONTENT);
        // Gate receiver should have been resolved with Approve.
        assert!(matches!(rx.await.unwrap(), HitlDecision::Approve));
    }

    #[tokio::test]
    async fn test_node_action_modify_without_args_returns_400() {
        let state = test_app_state();
        let app = create_router(state.clone());

        // Create a session
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        // POST modify without the required modified_args field
        let action_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/graph/{}/node/n1/action", created.id))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"modify"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(action_resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_node_action_nonexistent_session_returns_404() {
        let app = create_router(test_app_state());

        let action_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/graph/nonexistent-session/node/n1/action")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"approve"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(action_resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_knowledge_empty() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}/knowledge", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let knowledge: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert!(knowledge.is_empty());
    }

    #[tokio::test]
    async fn get_knowledge_lists_a_node_linked_to_two_messages_once() {
        use graphirm_graph::{InteractionData, KnowledgeData};

        let state = test_app_state();
        let app = create_router(state.clone());
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/sessions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: SessionResponse = serde_json::from_slice(&body).unwrap();
        let agent_id = {
            let sessions = state.sessions.read().await;
            sessions
                .get(&SessionId::from(created.id.as_str()))
                .unwrap()
                .session
                .id
                .clone()
        };

        let knowledge = state
            .graph
            .add_node(GraphNode::new(NodeType::Knowledge(KnowledgeData {
                entity: "RetryBudget".to_string(),
                entity_type: "api".to_string(),
                summary: String::new(),
                confidence: 0.9,
            })))
            .unwrap();
        for role in ["user", "assistant"] {
            let message = state
                .graph
                .add_node(GraphNode::new(NodeType::Interaction(InteractionData {
                    role: role.to_string(),
                    content: "RetryBudget".to_string(),
                    token_count: None,
                })))
                .unwrap();
            state
                .graph
                .add_edge(GraphEdge::new(
                    EdgeType::Produces,
                    agent_id.clone(),
                    message.clone(),
                ))
                .unwrap();
            state
                .graph
                .add_edge(GraphEdge::new(
                    EdgeType::DerivedFrom,
                    knowledge.clone(),
                    message,
                ))
                .unwrap();
        }

        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/graph/{}/knowledge", created.id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let listed: Vec<GraphNode> = serde_json::from_slice(&body).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, knowledge);
    }

    #[tokio::test]
    async fn test_delete_knowledge() {
        let app = create_router(test_app_state());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/knowledge")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"entity":"dedupe","entity_type":"test","summary":"one"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let node: GraphNode = serde_json::from_slice(&body).unwrap();
        assert!(matches!(node.node_type, NodeType::Knowledge(_)));
        let kid = node.id.0.clone();

        let del = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/knowledge/{kid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del.status(), StatusCode::NO_CONTENT);

        let again = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/knowledge/{kid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(again.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_knowledge_by_id_returns_the_node() {
        let app = create_router(test_app_state());

        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/knowledge")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"entity":"dedupe","entity_type":"test","summary":"one"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(create_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let created: GraphNode = serde_json::from_slice(&body).unwrap();
        let kid = created.id.0.clone();

        let get = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/knowledge/{kid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get.status(), StatusCode::OK);
        let body = axum::body::to_bytes(get.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let fetched: GraphNode = serde_json::from_slice(&body).unwrap();
        assert_eq!(fetched.id, created.id);
        match &fetched.node_type {
            NodeType::Knowledge(data) => assert_eq!(data.entity, "dedupe"),
            other => panic!("expected knowledge, got {other:?}"),
        }

        let missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/knowledge/does-not-exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let pinned = app
            .oneshot(
                Request::builder()
                    .uri("/api/knowledge/pinned")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pinned.status(), StatusCode::OK);
    }

    // ── GET /api/knowledge/search ─────────────────────────────────────────────

    fn add_test_knowledge(state: &AppState, entity: &str, entity_type: &str, summary: &str) {
        state
            .graph
            .add_node(GraphNode::new(NodeType::Knowledge(
                graphirm_graph::KnowledgeData {
                    entity: entity.to_string(),
                    entity_type: entity_type.to_string(),
                    summary: summary.to_string(),
                    confidence: 1.0,
                },
            )))
            .unwrap();
    }

    async fn search_get(app: Router, uri: &str, key: Option<&str>) -> (StatusCode, Vec<GraphNode>) {
        let mut req = Request::builder().uri(uri);
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        let resp = app.oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        let nodes = if status == StatusCode::OK {
            serde_json::from_slice(&body).unwrap()
        } else {
            vec![]
        };
        (status, nodes)
    }

    fn entities(nodes: &[GraphNode]) -> Vec<String> {
        nodes
            .iter()
            .map(|n| match &n.node_type {
                NodeType::Knowledge(k) => k.entity.clone(),
                other => panic!("expected knowledge, got {other:?}"),
            })
            .collect()
    }

    #[tokio::test]
    async fn search_knowledge_matches_words_case_insensitively() {
        let state = test_app_state();
        add_test_knowledge(
            &state,
            "retry-policy",
            "convention",
            "Retry S3 uploads three times",
        );
        add_test_knowledge(
            &state,
            "auth-flow",
            "lesson",
            "Login uses short-lived tokens",
        );
        add_test_knowledge(&state, "s3-bucket", "lesson", "Uploads go to one bucket");
        let app = create_router(state);

        let (status, nodes) =
            search_get(app.clone(), "/api/knowledge/search?q=UPLOADS", None).await;
        assert_eq!(status, StatusCode::OK);
        let mut found = entities(&nodes);
        found.sort();
        assert_eq!(found, vec!["retry-policy", "s3-bucket"]);

        let (status, nodes) = search_get(
            app.clone(),
            "/api/knowledge/search?q=uploads&entity_type=lesson",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(entities(&nodes), vec!["s3-bucket"]);

        let (status, nodes) =
            search_get(app, "/api/knowledge/search?q=nothing-like-this", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(nodes.is_empty());
    }

    #[tokio::test]
    async fn search_knowledge_rejects_blank_query() {
        let app = create_router(test_app_state());
        for uri in [
            "/api/knowledge/search",
            "/api/knowledge/search?q=",
            "/api/knowledge/search?q=%20%20",
        ] {
            let (status, _) = search_get(app.clone(), uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        }
    }

    #[tokio::test]
    async fn search_knowledge_caps_limit() {
        let state = test_app_state();
        for i in 0..(crate::types::MAX_SEARCH_LIMIT + 5) {
            add_test_knowledge(&state, &format!("note-{i}"), "lesson", "same topic");
        }
        let app = create_router(state);

        let (status, nodes) = search_get(
            app.clone(),
            "/api/knowledge/search?q=topic&limit=1000",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(nodes.len(), crate::types::MAX_SEARCH_LIMIT);

        let (status, nodes) =
            search_get(app.clone(), "/api/knowledge/search?q=topic&limit=3", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(nodes.len(), 3);

        let (status, nodes) = search_get(app, "/api/knowledge/search?q=topic", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(nodes.len(), 20);
    }

    #[tokio::test]
    async fn search_knowledge_needs_the_api_key() {
        let state = AppState {
            api_key: "test-key".to_string(),
            ..test_app_state()
        };
        add_test_knowledge(&state, "retry-policy", "convention", "Retry uploads");
        let app = create_router(state);

        let (status, _) = search_get(app.clone(), "/api/knowledge/search?q=retry", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) =
            search_get(app.clone(), "/api/knowledge/search?q=retry", Some("wrong")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, nodes) =
            search_get(app, "/api/knowledge/search?q=retry", Some("test-key")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(entities(&nodes), vec!["retry-policy"]);
    }

    // ── GET /api/pieces/search ────────────────────────────────────────────────

    /// Adds reply -> part (kind) -> line(s) with `Contains` edges; returns the reply id.
    fn add_test_piece(
        state: &AppState,
        heading: &str,
        kind: &str,
        lines: &[&str],
        at: chrono::DateTime<chrono::Utc>,
    ) -> NodeId {
        let reply = add_test_content(state, "reply", "", at);
        let mut part = GraphNode::new(NodeType::Content(ContentData {
            content_type: "reply_part".to_string(),
            path: None,
            body: heading.to_string(),
            language: None,
        }));
        part.metadata = serde_json::json!({ "kind": kind });
        part.created_at = at;
        let part_id = state.graph.add_node(part).unwrap();
        state
            .graph
            .add_edge(GraphEdge::new(
                EdgeType::Contains,
                reply.clone(),
                part_id.clone(),
            ))
            .unwrap();
        for text in lines {
            let line_id = add_test_content(state, "reply_line", text, at);
            state
                .graph
                .add_edge(GraphEdge::new(EdgeType::Contains, part_id.clone(), line_id))
                .unwrap();
        }
        reply
    }

    fn add_test_content(
        state: &AppState,
        content_type: &str,
        body: &str,
        at: chrono::DateTime<chrono::Utc>,
    ) -> NodeId {
        let mut node = GraphNode::new(NodeType::Content(ContentData {
            content_type: content_type.to_string(),
            path: None,
            body: body.to_string(),
            language: None,
        }));
        node.created_at = at;
        state.graph.add_node(node).unwrap()
    }

    async fn pieces_get(
        app: Router,
        uri: &str,
    ) -> (StatusCode, Vec<crate::types::PieceSearchResult>) {
        let resp = app
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        let items = if status == StatusCode::OK {
            serde_json::from_slice(&body).unwrap()
        } else {
            vec![]
        };
        (status, items)
    }

    #[tokio::test]
    async fn search_pieces_finds_by_text() {
        let state = test_app_state();
        let now = chrono::Utc::now();
        let reply = add_test_piece(
            &state,
            "Test results",
            "result",
            &["3 of 120 FAILED", "all other lines passed"],
            now,
        );
        // Not a reply piece: must never be returned.
        add_test_content(&state, "file", "failed in a file", now);
        let app = create_router(state);

        let (status, items) = pieces_get(app.clone(), "/api/pieces/search?q=failed").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].content_type, "reply_line");
        assert_eq!(items[0].text, "3 of 120 FAILED");
        assert_eq!(items[0].kind.as_deref(), Some("result"));
        assert_eq!(items[0].reply_id.as_deref(), Some(reply.0.as_str()));

        let (_, items) = pieces_get(app.clone(), "/api/pieces/search?q=test%20RESULTS").await;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].content_type, "reply_part");
        assert_eq!(items[0].reply_id.as_deref(), Some(reply.0.as_str()));

        let (status, items) = pieces_get(app, "/api/pieces/search?q=nothing-like-this").await;
        assert_eq!(status, StatusCode::OK);
        assert!(items.is_empty());
    }

    #[tokio::test]
    async fn search_pieces_filters_by_kind() {
        let state = test_app_state();
        let now = chrono::Utc::now();
        add_test_piece(&state, "Build", "result", &["build ok"], now);
        add_test_piece(&state, "Build plan", "plan", &["build next"], now);
        let app = create_router(state);

        let (_, items) = pieces_get(app.clone(), "/api/pieces/search?q=build").await;
        assert_eq!(items.len(), 4);

        let (_, items) = pieces_get(app.clone(), "/api/pieces/search?q=build&kind=plan").await;
        assert_eq!(items.len(), 2);
        assert!(items.iter().all(|i| i.kind.as_deref() == Some("plan")));

        let (_, items) = pieces_get(app, "/api/pieces/search?q=build&kind=nope").await;
        assert!(items.is_empty());
    }

    #[tokio::test]
    async fn search_pieces_is_newest_first() {
        let state = test_app_state();
        let now = chrono::Utc::now();
        for (i, name) in ["old", "middle", "new"].iter().enumerate() {
            let at = now - chrono::Duration::minutes(10 - i as i64);
            add_test_piece(&state, &format!("{name} topic"), "note", &[], at);
        }
        let app = create_router(state);

        let (_, items) = pieces_get(app, "/api/pieces/search?q=topic").await;
        let texts: Vec<_> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, vec!["new topic", "middle topic", "old topic"]);
    }

    #[tokio::test]
    async fn search_pieces_caps_limit() {
        let state = test_app_state();
        let now = chrono::Utc::now();
        for i in 0..(crate::types::MAX_SEARCH_LIMIT + 5) {
            add_test_piece(&state, &format!("part {i} topic"), "note", &[], now);
        }
        let app = create_router(state);

        let (_, items) = pieces_get(app.clone(), "/api/pieces/search?q=topic&limit=1000").await;
        assert_eq!(items.len(), crate::types::MAX_SEARCH_LIMIT);
        let (_, items) = pieces_get(app.clone(), "/api/pieces/search?q=topic&limit=3").await;
        assert_eq!(items.len(), 3);
        let (_, items) = pieces_get(app, "/api/pieces/search?q=topic").await;
        assert_eq!(items.len(), 20);
    }

    #[tokio::test]
    async fn search_pieces_rejects_blank_query() {
        let app = create_router(test_app_state());
        for uri in [
            "/api/pieces/search",
            "/api/pieces/search?q=",
            "/api/pieces/search?q=%20%20",
        ] {
            let (status, _) = pieces_get(app.clone(), uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        }
    }

    #[tokio::test]
    async fn search_pieces_needs_the_api_key() {
        let state = AppState {
            api_key: "test-key".to_string(),
            ..test_app_state()
        };
        add_test_piece(&state, "Retry", "note", &[], chrono::Utc::now());
        let app = create_router(state);

        let (status, _) = pieces_get(app.clone(), "/api/pieces/search?q=retry").await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/pieces/search?q=retry")
                    .header("authorization", "Bearer test-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ── GET /api/knowledge/list ───────────────────────────────────────────────

    #[tokio::test]
    async fn list_knowledge_returns_only_notes_newest_first() {
        let state = test_app_state();
        let now = chrono::Utc::now();
        for (entity, hours_ago) in [("oldest", 3), ("newest", 1), ("middle", 2)] {
            let mut node = GraphNode::new(NodeType::Knowledge(graphirm_graph::KnowledgeData {
                entity: entity.to_string(),
                entity_type: "lesson".to_string(),
                summary: "a note".to_string(),
                confidence: 1.0,
            }));
            node.created_at = now - chrono::Duration::hours(hours_ago);
            node.updated_at = node.created_at;
            state.graph.add_node(node).unwrap();
        }
        // Not a note: must not be listed.
        state
            .graph
            .add_node(GraphNode::new(NodeType::Interaction(
                graphirm_graph::InteractionData {
                    role: "user".to_string(),
                    content: "hello".to_string(),
                    token_count: None,
                },
            )))
            .unwrap();
        let app = create_router(state);

        let (status, nodes) = search_get(app.clone(), "/api/knowledge/list", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(entities(&nodes), vec!["newest", "middle", "oldest"]);

        let (status, nodes) = search_get(app, "/api/knowledge/list?limit=2", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(entities(&nodes), vec!["newest", "middle"]);
    }

    #[test]
    fn list_limit_is_capped() {
        use crate::types::{MAX_LIST_LIMIT, list_limit};
        assert_eq!(list_limit(5), 5);
        assert_eq!(list_limit(MAX_LIST_LIMIT), MAX_LIST_LIMIT);
        assert_eq!(list_limit(MAX_LIST_LIMIT + 1), MAX_LIST_LIMIT);
        assert_eq!(list_limit(usize::MAX), MAX_LIST_LIMIT);
    }

    #[tokio::test]
    async fn list_knowledge_needs_the_api_key() {
        let state = AppState {
            api_key: "test-key".to_string(),
            ..test_app_state()
        };
        add_test_knowledge(&state, "retry-policy", "convention", "Retry uploads");
        let app = create_router(state);

        let (status, _) = search_get(app.clone(), "/api/knowledge/list", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = search_get(app.clone(), "/api/knowledge/list", Some("wrong")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, nodes) = search_get(app, "/api/knowledge/list", Some("test-key")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(entities(&nodes), vec!["retry-policy"]);
    }

    // ── agent_event_to_sse ────────────────────────────────────────────────────

    #[test]
    fn agent_event_message_start_and_delta_map_to_sse() {
        use graphirm_agent::AgentEvent;
        use graphirm_graph::NodeId;
        use graphirm_llm::StreamEvent;

        let nid = NodeId::from("stream-node-1");
        let sse_start = agent_event_to_sse(
            "session-1",
            &AgentEvent::MessageStart {
                node_id: nid.clone(),
            },
        );
        assert!(matches!(
            sse_start.event_type,
            crate::types::SseEventType::MessageStart
        ));
        assert_eq!(sse_start.data["node_id"], "stream-node-1");

        let sse_delta = agent_event_to_sse(
            "session-1",
            &AgentEvent::MessageDelta {
                node_id: nid.clone(),
                delta: StreamEvent::TextDelta("chunk".into()),
            },
        );
        assert!(matches!(
            sse_delta.event_type,
            crate::types::SseEventType::MessageDelta
        ));
        assert_eq!(sse_delta.data["node_id"], "stream-node-1");
        assert_eq!(sse_delta.data["text"], "chunk");
    }

    #[test]
    fn agent_event_awaiting_approval_maps_to_sse_awaiting_approval() {
        use graphirm_agent::AgentEvent;
        use graphirm_graph::NodeId;

        let event = AgentEvent::AwaitingApproval {
            node_id: NodeId::from("n1"),
            tool_name: "write".to_string(),
            arguments: serde_json::json!({"path": "/tmp/x.rs"}),
            is_pause: false,
            hitl_judge: None,
        };
        let sse = agent_event_to_sse("session-1", &event);
        assert!(
            matches!(sse.event_type, crate::types::SseEventType::AwaitingApproval),
            "expected AwaitingApproval event type"
        );
        assert_eq!(sse.session_id, crate::types::SessionId::from("session-1"));
        assert_eq!(sse.data["tool_name"], "write");
        assert_eq!(sse.data["node_id"], "n1");
        assert_eq!(sse.data["is_pause"], false);
        assert_eq!(sse.data["arguments"]["path"], "/tmp/x.rs");
        assert!(
            sse.data.get("hitl_judge").is_none(),
            "hitl_judge must be omitted when None"
        );
    }

    #[test]
    fn agent_event_awaiting_approval_includes_hitl_judge_when_set() {
        use graphirm_agent::AgentEvent;
        use graphirm_graph::NodeId;

        let judge = serde_json::json!({
            "p_irreversible": 0.91,
            "action": "paused",
        });
        let event = AgentEvent::AwaitingApproval {
            node_id: NodeId::from("n2"),
            tool_name: "bash".to_string(),
            arguments: serde_json::json!({"command": "rm -rf /tmp/x"}),
            is_pause: false,
            hitl_judge: Some(judge.clone()),
        };
        let sse = agent_event_to_sse("session-1", &event);
        assert!(matches!(
            sse.event_type,
            crate::types::SseEventType::AwaitingApproval
        ));
        assert_eq!(sse.data["hitl_judge"], judge);
        assert_eq!(sse.data["hitl_judge"]["p_irreversible"], 0.91);
    }

    // ── trace-analysis ────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_trace_analysis_returns_ok() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/api/trace-analysis")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let report: graphirm_agent::trace_analysis::TraceReport =
            serde_json::from_slice(&body).unwrap();
        assert_eq!(report.sessions_analyzed, 0);
    }

    fn interaction_node(metadata: serde_json::Value) -> GraphNode {
        let mut node = GraphNode::new(NodeType::Interaction(graphirm_graph::InteractionData {
            role: "assistant".into(),
            content: "routed reply".into(),
            token_count: None,
        }));
        node.metadata = metadata;
        node
    }

    #[tokio::test]
    async fn routing_feedback_records_wrong_on_interaction() {
        let state = test_app_state();
        let graph = state.graph.clone();
        let id = graph
            .add_node(interaction_node(serde_json::json!({
                "routing_strategy": "jev_router"
            })))
            .unwrap();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/interactions/{}/routing-feedback", id.0))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"verdict":"wrong"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        let stored = graph.get_node(&id).unwrap();
        assert_eq!(
            stored
                .metadata
                .get("routing_feedback")
                .and_then(|v| v.as_str()),
            Some("wrong")
        );
    }

    #[tokio::test]
    async fn routing_feedback_unknown_verdict_returns_400() {
        let state = test_app_state();
        let graph = state.graph.clone();
        let id = graph
            .add_node(interaction_node(serde_json::json!({})))
            .unwrap();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/interactions/{}/routing-feedback", id.0))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"verdict":"maybe"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn routing_feedback_missing_node_returns_404() {
        let app = create_router(test_app_state());

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/interactions/missing-node/routing-feedback")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"verdict":"keep"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn routing_feedback_non_interaction_returns_400() {
        let state = test_app_state();
        let graph = state.graph.clone();
        let id = graph
            .add_node(GraphNode::new(NodeType::Knowledge(
                graphirm_graph::KnowledgeData {
                    entity: "note".into(),
                    entity_type: "test".into(),
                    summary: "not an interaction".into(),
                    confidence: 1.0,
                },
            )))
            .unwrap();
        let app = create_router(state);

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/interactions/{}/routing-feedback", id.0))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"verdict":"keep"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn routing_feedback_counts_in_strategy_report() {
        let graph = graphirm_graph::GraphStore::open_memory().unwrap();
        graph
            .add_node(interaction_node(serde_json::json!({
                "routing_strategy": "jev_router",
                "routing_feedback": "wrong"
            })))
            .unwrap();
        graph
            .add_node(interaction_node(serde_json::json!({
                "routing_strategy": "jev_router",
                "routing_feedback": "wrong"
            })))
            .unwrap();
        graph
            .add_node(interaction_node(serde_json::json!({
                "routing_strategy": "jev_router",
                "routing_feedback": "keep"
            })))
            .unwrap();
        graph
            .add_node(interaction_node(serde_json::json!({
                "routing_strategy": "jev_router"
            })))
            .unwrap();
        graph
            .add_node(interaction_node(serde_json::json!({
                "routing_feedback": "wrong"
            })))
            .unwrap();

        let reports = build_routing_report(&graph);
        assert_eq!(reports.len(), 1);
        let report = &reports[0];
        assert_eq!(report.strategy_name, "jev_router");
        assert_eq!(report.turn_count, 4);
        assert_eq!(report.wrong_count, 2);
        assert_eq!(report.keep_count, 1);
    }

    // ── POST /api/nodes/{node_id}/approval ───────────────────────────────────

    fn add_content_node(state: &AppState, content_type: &str, body: &str) -> NodeId {
        state
            .graph
            .add_node(GraphNode::new(NodeType::Content(ContentData {
                content_type: content_type.to_string(),
                path: None,
                body: body.to_string(),
                language: None,
            })))
            .unwrap()
    }

    async fn post_approval(
        app: Router,
        node_id: &str,
        body: &str,
        key: Option<&str>,
    ) -> (StatusCode, serde_json::Value) {
        let mut req = Request::builder()
            .method("POST")
            .uri(format!("/api/nodes/{node_id}/approval"))
            .header("content-type", "application/json");
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        let resp = app
            .oneshot(req.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap_or_default();
        (status, json)
    }

    fn find_edge_with_metadata(
        graph: &graphirm_graph::GraphStore,
        node_id: &NodeId,
        edge_type: EdgeType,
        by: &str,
    ) -> Option<GraphEdge> {
        let edges = graph.edges_for_node(node_id).unwrap();
        edges.into_iter().find(|e| {
            e.edge_type == edge_type && e.metadata.get("by").and_then(|v| v.as_str()) == Some(by)
        })
    }

    #[tokio::test]
    async fn post_node_approval_approved() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let (status, json) = post_approval(
            app,
            &node_id.0,
            r#"{"decision":"approved","by":"alice","source":"reviewer","note":"looks good"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "body: {json}");
        assert!(json.get("edge_id").and_then(|v| v.as_str()).is_some());
        assert!(json.get("approver_id").and_then(|v| v.as_str()).is_some());

        // Verify the edge exists
        let edge = find_edge_with_metadata(&state.graph, &node_id, EdgeType::ApprovedBy, "alice");
        assert!(edge.is_some(), "expected an ApprovedBy edge for alice");
        let edge = edge.unwrap();
        assert_eq!(
            edge.metadata.get("decision").and_then(|v| v.as_str()),
            Some("approved")
        );
        assert_eq!(
            edge.metadata.get("by").and_then(|v| v.as_str()),
            Some("alice")
        );
        assert_eq!(
            edge.metadata.get("source").and_then(|v| v.as_str()),
            Some("reviewer")
        );
        assert_eq!(
            edge.metadata.get("by_source").and_then(|v| v.as_str()),
            Some("caller")
        );
        assert_eq!(
            edge.metadata.get("note").and_then(|v| v.as_str()),
            Some("looks good")
        );

        // Verify the approver Agent node exists
        let agents = state.graph.get_agent_nodes().unwrap();
        let approver = agents.iter().find(|(_, d)| d.name == "approver:alice");
        assert!(approver.is_some(), "approver Agent node should exist");
        assert_eq!(approver.unwrap().1.model, "none");
        assert_eq!(approver.unwrap().1.status, "active");
    }

    #[tokio::test]
    async fn post_node_approval_rejected() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let (status, json) = post_approval(
            app,
            &node_id.0,
            r#"{"decision":"rejected","by":"bob","source":"maintainer"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "body: {json}");

        let edge = find_edge_with_metadata(&state.graph, &node_id, EdgeType::RejectedBy, "bob");
        assert!(edge.is_some(), "expected a RejectedBy edge for bob");
        let edge = edge.unwrap();
        assert_eq!(
            edge.metadata.get("decision").and_then(|v| v.as_str()),
            Some("rejected")
        );
        assert_eq!(
            edge.metadata.get("by").and_then(|v| v.as_str()),
            Some("bob")
        );
        assert_eq!(
            edge.metadata.get("source").and_then(|v| v.as_str()),
            Some("maintainer")
        );
        assert_eq!(
            edge.metadata.get("by_source").and_then(|v| v.as_str()),
            Some("caller")
        );
        assert!(
            edge.metadata.get("note").is_none()
                || edge.metadata.get("note").and_then(|v| v.as_str()).is_none()
        );
    }

    #[tokio::test]
    async fn post_node_approval_reuses_approver() {
        let state = test_app_state();
        let node_id_1 = add_content_node(&state, "file", "first");
        let node_id_2 = add_content_node(&state, "file", "second");
        let app = create_router(state.clone());

        // First approval
        let (status, _) = post_approval(
            app.clone(),
            &node_id_1.0,
            r#"{"decision":"approved","by":"charlie","source":"auto"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);

        // Second approval by same 'by' reuses the same approver
        let (status, _json2) = post_approval(
            app,
            &node_id_2.0,
            r#"{"decision":"approved","by":"charlie","source":"reviewer"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);

        // Only one approver:charlie agent node
        let agents = state.graph.get_agent_nodes().unwrap();
        let charlie_agents: Vec<_> = agents
            .iter()
            .filter(|(_, d)| d.name == "approver:charlie")
            .collect();
        assert_eq!(
            charlie_agents.len(),
            1,
            "should have exactly one approver:charlie node"
        );
    }

    #[tokio::test]
    async fn post_node_approval_unknown_node_404() {
        let app = create_router(test_app_state());

        let (status, _) = post_approval(
            app,
            "nonexistent-node",
            r#"{"decision":"approved","by":"alice","source":"reviewer"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn post_node_approval_bad_decision_400() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let (status, _) = post_approval(
            app,
            &node_id.0,
            r#"{"decision":"unknown","by":"alice","source":"reviewer"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // No edge was added
        let edges = state.graph.edges_for_node(&node_id).unwrap();
        assert!(edges.is_empty(), "no edge should have been added");
    }

    #[tokio::test]
    async fn post_node_approval_bad_source_400() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let (status, _) = post_approval(
            app,
            &node_id.0,
            r#"{"decision":"approved","by":"alice","source":"unknown"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let edges = state.graph.edges_for_node(&node_id).unwrap();
        assert!(edges.is_empty(), "no edge should have been added");
    }

    #[tokio::test]
    async fn post_node_approval_by_too_long_400() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let long_by = "a".repeat(101);
        let body = format!(r#"{{"decision":"approved","by":"{long_by}","source":"reviewer"}}"#);
        let (status, _) = post_approval(app, &node_id.0, &body, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let edges = state.graph.edges_for_node(&node_id).unwrap();
        assert!(edges.is_empty(), "no edge should have been added");
    }

    #[tokio::test]
    async fn post_node_approval_note_too_long_400() {
        let state = test_app_state();
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        let long_note = "x".repeat(2001);
        let body = format!(
            r#"{{"decision":"approved","by":"alice","source":"reviewer","note":"{long_note}"}}"#
        );
        let (status, _) = post_approval(app, &node_id.0, &body, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let edges = state.graph.edges_for_node(&node_id).unwrap();
        assert!(edges.is_empty(), "no edge should have been added");
    }

    #[tokio::test]
    async fn post_node_approval_needs_api_key() {
        let state = AppState {
            api_key: "secret".to_string(),
            ..test_app_state()
        };
        let node_id = add_content_node(&state, "file", "hello");
        let app = create_router(state.clone());

        // Without key
        let (status, _) = post_approval(
            app.clone(),
            &node_id.0,
            r#"{"decision":"approved","by":"alice","source":"reviewer"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // With correct key
        let (status, _) = post_approval(
            app,
            &node_id.0,
            r#"{"decision":"approved","by":"alice","source":"reviewer"}"#,
            Some("secret"),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
    }
}

#[cfg(test)]
mod workspace_tests {
    use super::sanitize_workspace_name;

    #[test]
    fn sanitize_trims_and_lowercases() {
        assert_eq!(sanitize_workspace_name("  MyApp  "), Some("myapp".into()));
    }

    #[test]
    fn sanitize_replaces_bad_chars() {
        assert_eq!(
            sanitize_workspace_name("My App/v2"),
            Some("my-app-v2".into())
        );
    }

    #[test]
    fn sanitize_collapses_dashes() {
        assert_eq!(sanitize_workspace_name("foo--bar"), Some("foo-bar".into()));
    }

    #[test]
    fn sanitize_strips_leading_trailing_dash() {
        assert_eq!(sanitize_workspace_name("--foo--"), Some("foo".into()));
    }

    #[test]
    fn sanitize_empty_returns_none() {
        assert_eq!(sanitize_workspace_name("   "), None);
        assert_eq!(sanitize_workspace_name("---"), None);
    }

    #[test]
    fn sanitize_preserves_valid_name() {
        assert_eq!(
            sanitize_workspace_name("my-project_2"),
            Some("my-project_2".into())
        );
    }
}

#[cfg(test)]
mod import_tests {
    use super::test_helpers::test_app_state;
    use super::*;
    use axum::body::Body;
    use http::Request;
    use tower::ServiceExt;

    /// Build a minimal graphirm SQLite database (one knowledge node) and return its bytes.
    fn make_small_db_bytes() -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.db");
        {
            let store = graphirm_graph::GraphStore::open(path.to_str().unwrap()).unwrap();
            let node = GraphNode::new(NodeType::Knowledge(graphirm_graph::KnowledgeData {
                entity: "x".to_string(),
                entity_type: "concept".to_string(),
                summary: "y".to_string(),
                confidence: 1.0,
            }));
            store.add_node(node).unwrap();
        }
        std::fs::read(&path).unwrap()
    }

    #[tokio::test]
    async fn import_returns_counts() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let bytes = make_small_db_bytes();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(bytes))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let counts: ImportCountsResponse = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(counts.nodes_added, 1);
        assert_eq!(counts.nodes_skipped, 0);
        assert_eq!(counts.edges_added, 0);
        assert_eq!(counts.edges_skipped, 0);
    }

    #[tokio::test]
    async fn import_idempotent() {
        let state = test_app_state();
        let app = create_router(state.clone());

        let bytes = make_small_db_bytes();

        // First import
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(bytes.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let counts: ImportCountsResponse = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(counts.nodes_added, 1);

        // Second import — same body, nothing added
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(bytes))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let counts: ImportCountsResponse = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(counts.nodes_added, 0);
        assert_eq!(counts.nodes_skipped, 1);
    }

    #[tokio::test]
    async fn import_empty_body_400() {
        let state = test_app_state();
        let app = create_router(state);

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn import_garbage_bytes_400() {
        let state = test_app_state();
        let app = create_router(state);

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(vec![0u8, 1u8, 2u8, 3u8]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn import_needs_api_key() {
        let state = AppState {
            api_key: "secret".to_string(),
            ..test_app_state()
        };
        let app = create_router(state.clone());

        let bytes = make_small_db_bytes();

        // Without API key
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(bytes.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // With correct API key
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/import")
                    .header("authorization", "Bearer secret")
                    .header("content-type", "application/octet-stream")
                    .body(Body::from(bytes))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
}

#[cfg(test)]
mod rate_limit_response_tests {
    use super::{governor_error_response, rate_limit_burst};
    use axum::body::to_bytes;
    use tower_governor::errors::GovernorError;

    #[tokio::test]
    async fn zero_second_wait_becomes_one_second() {
        let response = governor_error_response(GovernorError::TooManyRequests {
            wait_time: 0,
            headers: None,
        });
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get("retry-after")
                .unwrap()
                .to_str()
                .unwrap(),
            "1"
        );
        assert_eq!(
            response
                .headers()
                .get("x-ratelimit-after")
                .unwrap()
                .to_str()
                .unwrap(),
            "1"
        );
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert_eq!(text, "Too Many Requests! Wait for 1s");
    }

    #[tokio::test]
    async fn longer_wait_is_kept() {
        let response = governor_error_response(GovernorError::TooManyRequests {
            wait_time: 4,
            headers: None,
        });
        assert_eq!(
            response
                .headers()
                .get("retry-after")
                .unwrap()
                .to_str()
                .unwrap(),
            "4"
        );
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            String::from_utf8(body.to_vec()).unwrap(),
            "Too Many Requests! Wait for 4s"
        );
    }

    #[test]
    fn burst_defaults_to_sixty_and_accepts_a_positive_override() {
        assert_eq!(rate_limit_burst(None), 60);
        assert_eq!(rate_limit_burst(Some("0")), 60);
        assert_eq!(rate_limit_burst(Some("nope")), 60);
        assert_eq!(rate_limit_burst(Some("1000")), 1000);
    }
}
