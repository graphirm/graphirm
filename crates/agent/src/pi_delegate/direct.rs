//! Run Pi without Graphirm's agent and record the run in the graph (P-0014).
//!
//! An orchestrator that wants Pi to code and Graphirm to remember the run calls [`run_pi_direct`]
//! (or `graphirm pi-run`). It takes the same code path as the `delegate_pi` tool, so the graph looks
//! the same as for a delegation: a Task node, a Pi Agent node, one node per Pi tool call and the reply
//! in labelled pieces. Above them sit a director Agent node named [`DIRECTOR_NAME`] and a user
//! Interaction node holding the task as given. Graphirm calls no model: no agent turn and no
//! destructive-action judge.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

use graphirm_graph::GraphStore;
use graphirm_graph::edges::{EdgeType, GraphEdge};
use graphirm_graph::nodes::{AgentData, GraphNode, InteractionData, NodeId, NodeType, TaskStatus};
use graphirm_tools::{Tool, ToolContext, ToolError};
use serde::Serialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::tool::PiDelegateTool;
use crate::config::PiConfig;
use crate::error::AgentError;

/// Name of the Agent node a direct run is recorded under.
pub const DIRECTOR_NAME: &str = "orchestrator";

/// What a direct run printed and where it is in the graph.
#[derive(Debug, Clone, Serialize)]
pub struct DirectRun {
    /// The director Agent node this run hangs under.
    pub director_id: String,
    /// The Task node of the run; `None` only when Pi never started (not installed, bad config).
    pub task_id: Option<String>,
    /// `true` when the run's Task was recorded as completed (Pi gave a final answer).
    pub ok: bool,
    /// Pi's summary on success, or the reason it failed.
    pub summary: String,
}

/// Starts Pi in `workdir` with `task` and records the run in `graph`.
///
/// `pi` is `[agent.pi]` from the config; `enabled` is not required here (it only decides whether
/// the agent gets the `delegate_pi` tool), but binary, provider and model must be set. A
/// `timeout_seconds` of 0 means Pi's default. `timeout` can only lower the configured cap.
pub async fn run_pi_direct(
    graph: Arc<GraphStore>,
    workdir: &Path,
    mut pi: PiConfig,
    task: &str,
    timeout: Option<Duration>,
) -> Result<DirectRun, AgentError> {
    if pi.binary.trim().is_empty() || pi.provider.trim().is_empty() || pi.model.trim().is_empty() {
        return Err(AgentError::Workflow(
            "[agent.pi] needs binary, provider and model for a direct run".to_string(),
        ));
    }
    if task.trim().is_empty() {
        return Err(AgentError::Workflow("the task is empty".to_string()));
    }
    if pi.timeout_seconds == 0 {
        pi.timeout_seconds = PiConfig::default().timeout_seconds;
    }
    pi.enabled = true;

    let director = GraphNode::new(NodeType::Agent(AgentData {
        name: DIRECTOR_NAME.to_string(),
        model: "none".to_string(),
        system_prompt: None,
        status: "active".to_string(),
    }));
    let request = GraphNode::new(NodeType::Interaction(InteractionData {
        role: "user".to_string(),
        content: task.to_string(),
        token_count: None,
    }));
    let director_id = graph.add_node(director)?;
    let request_id = graph.add_node(request)?;
    graph.add_edge(GraphEdge::new(
        EdgeType::Produces,
        director_id.clone(),
        request_id.clone(),
    ))?;

    let ctx = ToolContext {
        graph: graph.clone(),
        agent_id: director_id.clone(),
        interaction_id: request_id,
        working_dir: workdir.to_path_buf(),
        signal: CancellationToken::new(),
        turn: 1,
        turn_pos_counter: Arc::new(AtomicU32::new(0)),
        knowledge_retriever: None,
        impact_provider: None,
        disable_bash: false,
        auto_link_write_to_planning: false,
        event_sink: None,
    };
    let mut args = json!({ "task": task });
    if let Some(t) = timeout {
        args["timeout_seconds"] = json!(t.as_secs().max(1));
    }
    let result = PiDelegateTool::new(pi, None).execute(args, &ctx).await;
    let task_id = delegated_task(&graph, &director_id)?;
    let completed = match &task_id {
        Some(id) => matches!(
            graph.get_node(id)?.node_type,
            NodeType::Task(ref t) if t.status == TaskStatus::Completed
        ),
        None => false,
    };
    let (ok, summary) = match result {
        Ok(out) => (completed && !out.is_error, out.content),
        Err(e) => (false, describe(&e)),
    };
    Ok(DirectRun {
        director_id: director_id.to_string(),
        task_id: task_id.map(|id| id.to_string()),
        ok,
        summary,
    })
}

fn delegated_task(graph: &GraphStore, director: &NodeId) -> Result<Option<NodeId>, AgentError> {
    Ok(graph
        .edges_for_node(director)?
        .into_iter()
        .find(|e| e.edge_type == EdgeType::DelegatesTo && &e.source == director)
        .map(|e| e.target))
}

fn describe(e: &ToolError) -> String {
    match e {
        ToolError::Timeout(secs) => format!("Pi was stopped after {secs} s"),
        other => other.to_string(),
    }
}
