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

use graphirm_graph::edges::{EdgeType, GraphEdge};
use graphirm_graph::nodes::{
    AgentData, ContentData, GraphNode, InteractionData, NodeId, NodeType, TaskStatus,
};
use graphirm_graph::{Direction, GraphStore};
use graphirm_tools::{Tool, ToolContext, ToolError};
use serde::Serialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::cost::RunCost;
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
    /// Finished model turns, over all tries.
    pub turns: u32,
    /// What those turns cost, over all tries; `None` when Pi reported no price.
    pub cost_usd: Option<f64>,
    /// `false` when more may have been paid for than `cost_usd` says.
    pub cost_complete: bool,
}

impl DirectRun {
    fn set_cost(&mut self, cost: &RunCost) {
        self.turns = cost.turns;
        self.cost_usd = cost.usd;
        self.cost_complete = cost.complete();
    }
}

/// Starts Pi in `workdir` with `task` and records the run in `graph`.
///
/// `pi` is `[agent.pi]` from the config; `enabled` is not required here (it only decides whether
/// the agent gets the `delegate_pi` tool), but binary, provider and model must be set. A
/// `timeout_seconds` of 0 means Pi's default. `timeout` can only lower the configured cap.
pub async fn run_pi_direct(
    graph: Arc<GraphStore>,
    workdir: &Path,
    pi: PiConfig,
    task: &str,
    timeout: Option<Duration>,
) -> Result<DirectRun, AgentError> {
    let pi = checked_config(pi, task)?;
    let director_id = add_director(&graph)?;
    let (run, _) = delegate_once(&graph, &director_id, workdir, &pi, task, timeout).await?;
    Ok(run)
}

fn checked_config(mut pi: PiConfig, task: &str) -> Result<PiConfig, AgentError> {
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
    Ok(pi)
}

fn add_director(graph: &GraphStore) -> Result<NodeId, AgentError> {
    let director = GraphNode::new(NodeType::Agent(AgentData {
        name: DIRECTOR_NAME.to_string(),
        model: "none".to_string(),
        system_prompt: None,
        status: "active".to_string(),
    }));
    Ok(graph.add_node(director)?)
}

/// One delegation under `director_id`: a user Interaction holding `task`, then Pi on it. Returns
/// the run and what it cost.
async fn delegate_once(
    graph: &Arc<GraphStore>,
    director_id: &NodeId,
    workdir: &Path,
    pi: &PiConfig,
    task: &str,
    timeout: Option<Duration>,
) -> Result<(DirectRun, RunCost), AgentError> {
    let request = GraphNode::new(NodeType::Interaction(InteractionData {
        role: "user".to_string(),
        content: task.to_string(),
        token_count: None,
    }));
    let request_id = graph.add_node(request)?;
    graph.add_edge(GraphEdge::new(
        EdgeType::Produces,
        director_id.clone(),
        request_id.clone(),
    ))?;
    let earlier = delegated_tasks(graph, director_id)?;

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
    let before = git_tree(workdir).await;
    let mut args = json!({ "task": task });
    if let Some(t) = timeout {
        args["timeout_seconds"] = json!(t.as_secs().max(1));
    }
    let result = PiDelegateTool::new(pi.clone(), None)
        .execute(args, &ctx)
        .await;
    let task_id = delegated_tasks(graph, director_id)?
        .into_iter()
        .find(|id| !earlier.contains(id));
    if let Some(id) = &task_id {
        let after = git_tree(workdir).await;
        if let Err(e) = record_file_changes(graph, id, workdir, before, after).await {
            tracing::warn!(task_id = %id, error = %e, "could not record file changes");
        }
    }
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
    let cost = match &task_id {
        Some(id) => recorded_cost(graph, id)?,
        None => RunCost::default(),
    };
    let mut run = DirectRun {
        director_id: director_id.to_string(),
        task_id: task_id.map(|id| id.to_string()),
        ok,
        summary,
        turns: 0,
        cost_usd: None,
        cost_complete: false,
    };
    run.set_cost(&cost);
    Ok((run, cost))
}

/// The totals on the Pi Agent node of a run's Task.
fn recorded_cost(graph: &GraphStore, task_id: &NodeId) -> Result<RunCost, AgentError> {
    let agents = graph.neighbors(task_id, Some(EdgeType::SpawnedBy), Direction::Outgoing)?;
    Ok(agents
        .first()
        .map(|a| RunCost::from_metadata(&a.metadata))
        .unwrap_or_default())
}

/// Most changed paths recorded for one try.
const MAX_CHANGED_PATHS: usize = 500;
/// Path components whose files are never recorded as changes.
const IGNORED_COMPONENTS: &[&str] = &[".pi", ".graphirm", "__pycache__"];

/// The work folder as a git tree id, taken through a temporary index so the real index and HEAD
/// stay as they are. Includes untracked files that are not ignored. `Err` says why not.
async fn git_tree(workdir: &Path) -> Result<String, String> {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let index = std::env::temp_dir().join(format!(
        "graphirm-index-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let result = git_tree_with(workdir, &index).await;
    let _ = std::fs::remove_file(&index);
    result
}

async fn git_tree_with(workdir: &Path, index: &Path) -> Result<String, String> {
    if git(workdir, None, &["rev-parse", "--is-inside-work-tree"])
        .await
        .is_err()
    {
        return Err("not a git checkout".to_string());
    }
    if git(workdir, None, &["rev-parse", "--verify", "-q", "HEAD"])
        .await
        .is_ok()
    {
        git(workdir, Some(index), &["read-tree", "HEAD"]).await?;
    }
    git(workdir, Some(index), &["add", "-A"]).await?;
    Ok(git(workdir, Some(index), &["write-tree"])
        .await?
        .trim()
        .to_string())
}

async fn git(workdir: &Path, index: Option<&Path>, args: &[&str]) -> Result<String, String> {
    let mut cmd = tokio::process::Command::new("git");
    cmd.args(args)
        .current_dir(workdir)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    if let Some(index) = index {
        cmd.env("GIT_INDEX_FILE", index);
    }
    let out = cmd
        .output()
        .await
        .map_err(|e| format!("git did not start: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git {} failed: {}", args[0], err.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Paths that differ between two trees, relative to the work folder, as `(change, path)`.
async fn changed_paths(
    workdir: &Path,
    before: &str,
    after: &str,
) -> Result<Vec<(&'static str, String)>, String> {
    let raw = git(
        workdir,
        None,
        &[
            "diff-tree",
            "-r",
            "-z",
            "--name-status",
            "--no-renames",
            "--relative",
            before,
            after,
        ],
    )
    .await?;
    let mut parts = raw.split('\0');
    let mut out = Vec::new();
    while let (Some(status), Some(path)) = (parts.next(), parts.next()) {
        let change = match status {
            "A" => "added",
            "D" => "deleted",
            _ => "modified",
        };
        let ignored = path.split('/').any(|c| IGNORED_COMPONENTS.contains(&c));
        if !ignored {
            out.push((change, path.to_string()));
        }
    }
    Ok(out)
}

/// Lexically cleaned `path` (no `.` parts), absolute against `workdir`.
pub(crate) fn resolve_in(workdir: &Path, path: &str) -> std::path::PathBuf {
    let joined = workdir.join(path);
    joined
        .components()
        .filter(|c| !matches!(c, std::path::Component::CurDir))
        .collect()
}

/// Writes a `file` Content node per path changed during the try, with `Modifies` from the try's
/// Task and from every edit/write call of the try that names the path. When git cannot say what
/// changed, records nothing and notes why on the Task.
async fn record_file_changes(
    graph: &GraphStore,
    task_id: &NodeId,
    workdir: &Path,
    before: Result<String, String>,
    after: Result<String, String>,
) -> Result<(), AgentError> {
    let changes = match (before, after) {
        (Ok(b), Ok(a)) if b == a => Ok(Vec::new()),
        (Ok(b), Ok(a)) => changed_paths(workdir, &b, &a).await,
        (Err(e), _) | (_, Err(e)) => Err(e),
    };
    let mut task = graph.get_node(task_id)?;
    let mut changes = match changes {
        Ok(c) => c,
        Err(reason) => {
            task.metadata["file_changes"] = json!("unavailable");
            task.metadata["file_changes_reason"] = json!(reason);
            graph.update_node(task_id, task)?;
            return Ok(());
        }
    };
    if changes.len() > MAX_CHANGED_PATHS {
        task.metadata["file_changes_truncated"] = json!(changes.len());
        changes.truncate(MAX_CHANGED_PATHS);
        graph.update_node(task_id, task)?;
    }
    // Absolute, so stored paths are absolute and call paths compare equal to git's.
    let root = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    // Pi's edit/write calls of this try, by the file they name.
    let mut calls: Vec<(std::path::PathBuf, NodeId)> = Vec::new();
    for agent in graph.neighbors(task_id, Some(EdgeType::SpawnedBy), Direction::Outgoing)? {
        for node in graph.neighbors(&agent.id, Some(EdgeType::Produces), Direction::Outgoing)? {
            if let Some(p) = node.metadata.get("path").and_then(|p| p.as_str()) {
                calls.push((resolve_in(&root, p), node.id));
            }
        }
    }
    for (change, rel) in changes {
        let full = resolve_in(&root, &rel);
        let mut node = GraphNode::new(NodeType::Content(ContentData {
            content_type: "file".to_string(),
            path: Some(full.to_string_lossy().to_string()),
            body: String::new(),
            language: None,
        }));
        node.metadata = json!({ "change": change, "source": "git" });
        let file_id = graph.add_node(node)?;
        graph.add_edge(GraphEdge::new(
            EdgeType::Modifies,
            task_id.clone(),
            file_id.clone(),
        ))?;
        for (path, call) in &calls {
            if *path == full {
                graph.add_edge(GraphEdge::new(
                    EdgeType::Modifies,
                    call.clone(),
                    file_id.clone(),
                ))?;
            }
        }
    }
    Ok(())
}

fn delegated_tasks(graph: &GraphStore, director: &NodeId) -> Result<Vec<NodeId>, AgentError> {
    Ok(graph
        .edges_for_node(director)?
        .into_iter()
        .filter(|e| e.edge_type == EdgeType::DelegatesTo && &e.source == director)
        .map(|e| e.target)
        .collect())
}

fn describe(e: &ToolError) -> String {
    match e {
        ToolError::Timeout(secs) => format!("Pi was stopped after {secs} s"),
        other => other.to_string(),
    }
}

/// Most covering tests named in the task (P-0015).
pub const MAX_COVERING_TESTS: usize = 20;
/// Lines of test output sent back to Pi after a failing test run.
pub const FEEDBACK_LINES: usize = 40;
const FEEDBACK_CHARS: usize = 8000;
const MAX_TEST_FILE_BYTES: u64 = 1024 * 1024;
const MAX_FILES_SEEN: usize = 50_000;
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    "venv",
    "target",
    "build",
    "dist",
    "__pycache__",
    "site-packages",
];

/// The helps a checked run adds around Pi (P-0015). The default adds none.
#[derive(Debug, Clone, Default)]
pub struct Checks {
    /// Files the change may touch, relative to the work folder. Existing test files that name a
    /// non-test target are listed in the task as covering tests.
    pub targets: Vec<String>,
    /// Test command, run with `sh -c` in the work folder after each try.
    pub test: Option<String>,
    /// How many more tries Pi gets after a failing test run.
    pub retries: u32,
}

/// A direct run with checks: the last try's result and what the checks found.
#[derive(Debug, Clone, Serialize)]
pub struct CheckedRun {
    #[serde(flatten)]
    pub run: DirectRun,
    /// How many times Pi was started.
    pub tries: u32,
    /// Whether the last test run passed; `None` without a test command or when it never ran.
    pub tests_passed: Option<bool>,
    /// The covering tests named in the task, relative to the work folder.
    pub covering_tests: Vec<String>,
}

/// [`run_pi_direct`] with checks: names the covering tests and the test command in the task, runs
/// the test command after Pi finishes and, while it fails, starts Pi again with the failure (at
/// most `checks.retries` more times). Every try is its own delegation under one director, and every
/// test run is a Content node produced by that try's Task. `ok` needs Pi to finish and, with a
/// test command, the tests to pass.
pub async fn run_pi_checked(
    graph: Arc<GraphStore>,
    workdir: &Path,
    pi: PiConfig,
    task: &str,
    timeout: Option<Duration>,
    checks: Checks,
) -> Result<CheckedRun, AgentError> {
    let pi = checked_config(pi, task)?;
    let test = checks.test.filter(|t| !t.trim().is_empty());
    let covering = covering_tests(workdir, &checks.targets);
    let director_id = add_director(&graph)?;
    let test_cap = timeout.unwrap_or(Duration::from_secs(pi.timeout_seconds));

    let mut prompt = first_task(task, &covering, test.as_deref());
    let mut tries = 0;
    let mut total = RunCost::default();
    loop {
        tries += 1;
        let (mut run, cost) =
            delegate_once(&graph, &director_id, workdir, &pi, &prompt, timeout).await?;
        total.add_run(&cost);
        run.set_cost(&total);
        let (Some(cmd), Some(task_id)) = (test.as_deref(), run.task_id.clone()) else {
            return Ok(CheckedRun {
                run,
                tries,
                tests_passed: None,
                covering_tests: covering,
            });
        };
        let outcome = run_tests(workdir, cmd, test_cap).await;
        record_test_run(&graph, &NodeId(task_id), cmd, &outcome)?;
        let passed = outcome.passed();
        if passed || tries > checks.retries {
            run.ok = run.ok && passed;
            return Ok(CheckedRun {
                run,
                tries,
                tests_passed: Some(passed),
                covering_tests: covering,
            });
        }
        prompt = retry_task(task, &covering, cmd, &outcome.tail);
    }
}

fn first_task(task: &str, covering: &[String], test: Option<&str>) -> String {
    let mut out = task.trim_end().to_string();
    if !covering.is_empty() {
        out.push_str(
            "\n\nThese existing tests cover the code you change. Read them before writing code; \
             every one must still pass:\n",
        );
        for t in covering {
            out.push_str("- ");
            out.push_str(t);
            out.push('\n');
        }
    }
    if let Some(cmd) = test {
        out.push_str("\nThe test command, which works in this folder: ");
        out.push_str(cmd);
        out.push('\n');
    }
    out
}

fn retry_task(task: &str, covering: &[String], cmd: &str, tail: &str) -> String {
    let mut out = first_task(task, covering, Some(cmd));
    out.push_str(
        "\nYour change is already in this folder, but the test command fails. The end of its \
         output:\n\n",
    );
    out.push_str(tail);
    out.push_str(
        "\n\nFix the code so every test passes. Do not delete, skip or weaken any test.\n",
    );
    out
}

/// Exit and output of one test run.
#[derive(Debug, Clone)]
struct TestOutcome {
    /// Exit code; `None` when the command could not start, was killed or ran out of time.
    code: Option<i32>,
    /// The last [`FEEDBACK_LINES`] lines of stdout and stderr together.
    tail: String,
}

impl TestOutcome {
    fn passed(&self) -> bool {
        self.code == Some(0)
    }
}

async fn run_tests(workdir: &Path, cmd: &str, cap: Duration) -> TestOutcome {
    let child = tokio::process::Command::new("sh")
        .arg("-c")
        .arg(format!("exec 2>&1; {cmd}"))
        .current_dir(workdir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn();
    let child = match child {
        Ok(c) => c,
        Err(e) => {
            return TestOutcome {
                code: None,
                tail: format!("the test command did not start: {e}"),
            };
        }
    };
    match tokio::time::timeout(cap, child.wait_with_output()).await {
        Ok(Ok(out)) => TestOutcome {
            code: out.status.code(),
            tail: tail_of(&String::from_utf8_lossy(&out.stdout)),
        },
        Ok(Err(e)) => TestOutcome {
            code: None,
            tail: format!("the test command failed: {e}"),
        },
        Err(_) => TestOutcome {
            code: None,
            tail: format!("the test command was stopped after {} s", cap.as_secs()),
        },
    }
}

fn tail_of(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(FEEDBACK_LINES);
    let tail = lines[start..].join("\n");
    if tail.len() <= FEEDBACK_CHARS {
        return tail;
    }
    let mut cut = tail.len() - FEEDBACK_CHARS;
    while !tail.is_char_boundary(cut) {
        cut += 1;
    }
    tail[cut..].to_string()
}

fn record_test_run(
    graph: &GraphStore,
    task_id: &NodeId,
    cmd: &str,
    outcome: &TestOutcome,
) -> Result<(), AgentError> {
    let mut node = GraphNode::new(NodeType::Content(ContentData {
        content_type: "test_run".to_string(),
        path: None,
        body: outcome.tail.clone(),
        language: None,
    }));
    node.metadata =
        json!({ "command": cmd, "exit_code": outcome.code, "passed": outcome.passed() });
    let id = graph.add_node(node)?;
    graph.add_edge(GraphEdge::new(EdgeType::Produces, task_id.clone(), id))?;
    Ok(())
}

/// Whether a path, relative to the work folder, names a test file: `test_*`, `*_test.*`, or
/// anything under a `tests` folder.
pub fn is_test_path(rel: &str) -> bool {
    let rel = rel.replace('\\', "/");
    let name = rel.rsplit('/').next().unwrap_or("");
    name.starts_with("test_") || name.contains("_test.") || rel.split('/').any(|c| c == "tests")
}

/// Existing test files under `workdir` that mention a non-test target by its file stem, those in
/// a target's own folder first, at most [`MAX_COVERING_TESTS`].
pub fn covering_tests(workdir: &Path, targets: &[String]) -> Vec<String> {
    let stems: Vec<(String, String)> = targets
        .iter()
        .map(|t| t.trim().trim_start_matches("./").replace('\\', "/"))
        .filter(|t| !t.is_empty() && !is_test_path(t))
        .filter_map(|t| {
            let p = Path::new(&t);
            let stem = p.file_stem()?.to_str()?.to_string();
            let dir = p
                .parent()
                .and_then(|d| d.to_str())
                .unwrap_or("")
                .to_string();
            (stem.len() >= 3).then_some((stem, dir))
        })
        .collect();
    if stems.is_empty() {
        return Vec::new();
    }
    let mut files = Vec::new();
    collect_test_files(workdir, workdir, &mut files, &mut 0);
    let mut found: Vec<(bool, String)> = files
        .into_iter()
        .filter_map(|rel| {
            let meta = std::fs::metadata(workdir.join(&rel)).ok()?;
            if meta.len() > MAX_TEST_FILE_BYTES {
                return None;
            }
            let text = std::fs::read_to_string(workdir.join(&rel)).ok()?;
            let dir = rel.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
            let mut hit = false;
            let mut near = false;
            for (stem, sdir) in &stems {
                if text.contains(stem.as_str()) {
                    hit = true;
                    near |= dir == sdir;
                }
            }
            hit.then_some((!near, rel))
        })
        .collect();
    found.sort();
    found
        .into_iter()
        .take(MAX_COVERING_TESTS)
        .map(|(_, rel)| rel)
        .collect()
}

fn collect_test_files(root: &Path, dir: &Path, out: &mut Vec<String>, seen: &mut usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        if *seen >= MAX_FILES_SEEN {
            return;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if name.starts_with('.') || SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            collect_test_files(root, &entry.path(), out, seen);
        } else if kind.is_file() {
            *seen += 1;
            let Ok(rel) = entry.path().strip_prefix(root).map(|p| p.to_path_buf()) else {
                continue;
            };
            let rel = rel.to_string_lossy().replace('\\', "/");
            if is_test_path(&rel) {
                out.push(rel);
            }
        }
    }
}
