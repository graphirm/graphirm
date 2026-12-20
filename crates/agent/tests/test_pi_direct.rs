//! P-0014: `run_pi_direct` (behind `graphirm pi-run`) records a Pi run without Graphirm's agent, in
//! the same shape as a `delegate_pi` delegation. Uses the offline fake Pi.

use std::sync::Arc;

use graphirm_agent::config::PiConfig;
use graphirm_agent::pi_delegate::{DIRECTOR_NAME, run_pi_direct};
use graphirm_graph::edges::EdgeType;
use graphirm_graph::nodes::{GraphNode, NodeId, NodeType, TaskStatus};
use graphirm_graph::{Direction, GraphStore};

const FAKE_PI: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pi/fake_pi.sh");

fn fake_pi(knobs: &[(&str, &str)]) -> PiConfig {
    let mut extra_args = vec!["--fake-knob".to_string(), "FAKE_PI_DELAY_MS=0".to_string()];
    for (k, v) in knobs {
        extra_args.push("--fake-knob".to_string());
        extra_args.push(format!("{k}={v}"));
    }
    PiConfig {
        enabled: false, // a direct run does not need the agent's tool switched on
        binary: FAKE_PI.to_string(),
        provider: "openrouter".to_string(),
        model: "test/model".to_string(),
        timeout_seconds: 60,
        trust_project: false,
        extra_args,
        max_result_chars: 4000,
    }
}

fn store(dir: &tempfile::TempDir) -> Arc<GraphStore> {
    Arc::new(GraphStore::open(dir.path().join("graph.db").to_str().unwrap()).expect("graph"))
}

fn out(graph: &GraphStore, id: &NodeId, edge: EdgeType) -> Vec<GraphNode> {
    graph
        .neighbors(id, Some(edge), Direction::Outgoing)
        .expect("neighbors")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_direct_run_is_recorded_like_a_delegation() {
    let dir = tempfile::TempDir::new().unwrap();
    let graph = store(&dir);
    let run = run_pi_direct(
        graph.clone(),
        dir.path(),
        fake_pi(&[]),
        "make hello.txt",
        None,
    )
    .await
    .expect("run");
    assert!(run.ok, "{run:?}");
    assert!(run.summary.contains("hi"), "{}", run.summary);

    let director = NodeId(run.director_id.clone());
    match graph.get_node(&director).unwrap().node_type {
        NodeType::Agent(a) => assert_eq!(a.name, DIRECTOR_NAME),
        other => panic!("director is {}", other.type_name()),
    }
    // The request as given, under the director.
    let requests = out(&graph, &director, EdgeType::Produces);
    assert_eq!(requests.len(), 1);
    match &requests[0].node_type {
        NodeType::Interaction(i) => assert!(i.role == "user" && i.content == "make hello.txt"),
        other => panic!("request is {}", other.type_name()),
    }
    // The Task, completed, with Pi's tool calls under its Pi Agent.
    let tasks = out(&graph, &director, EdgeType::DelegatesTo);
    assert_eq!(tasks.len(), 1);
    assert_eq!(Some(tasks[0].id.to_string()), run.task_id);
    match &tasks[0].node_type {
        NodeType::Task(t) => assert_eq!(t.status, TaskStatus::Completed),
        other => panic!("task is {}", other.type_name()),
    }
    assert_eq!(tasks[0].metadata["tool_calls"], 4);
    let agents = out(&graph, &tasks[0].id, EdgeType::SpawnedBy);
    assert_eq!(agents.len(), 1, "one Pi Agent");
    let tool_nodes = out(&graph, &agents[0].id, EdgeType::Produces)
        .into_iter()
        .filter(|n| matches!(&n.node_type, NodeType::Interaction(i) if i.role == "tool"))
        .count();
    assert_eq!(tool_nodes, 4);

    // The run is in the database, not only in memory.
    drop(graph);
    let again = store(&dir);
    assert!(again.get_node(&tasks[0].id).is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pi_that_stops_without_an_answer_is_recorded_as_failed() {
    let dir = tempfile::TempDir::new().unwrap();
    let graph = store(&dir);
    let run = run_pi_direct(
        graph.clone(),
        dir.path(),
        fake_pi(&[("FAKE_PI_NO_END", "1"), ("FAKE_PI_EXIT", "2")]),
        "x",
        None,
    )
    .await
    .expect("run");
    assert!(!run.ok, "{run:?}");
    let task = graph
        .get_node(&NodeId(run.task_id.clone().expect("a task")))
        .unwrap();
    match task.node_type {
        NodeType::Task(t) => assert_eq!(t.status, TaskStatus::Failed),
        other => panic!("task is {}", other.type_name()),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_pi_no_task_and_bad_config_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let graph = store(&dir);
    let mut missing = fake_pi(&[]);
    missing.binary = dir.path().join("no-such-pi").display().to_string();
    let run = run_pi_direct(graph.clone(), dir.path(), missing, "x", None)
        .await
        .expect("run");
    assert!(!run.ok && run.task_id.is_none(), "{run:?}");

    let mut blank = fake_pi(&[]);
    blank.model = " ".to_string();
    assert!(
        run_pi_direct(graph.clone(), dir.path(), blank, "x", None)
            .await
            .is_err()
    );
    assert!(
        run_pi_direct(graph, dir.path(), fake_pi(&[]), "  ", None)
            .await
            .is_err()
    );
}

/// A fixture where Pi edits `A` with its edit tool and runs one bash call.
fn edit_fixture(dir: &std::path::Path) -> String {
    let lines = [
        r#"{"type":"session","version":3,"id":"s1","timestamp":"2026-01-01T00:00:00Z","cwd":"/w"}"#,
        r#"{"type":"agent_start"}"#,
        r#"{"type":"tool_execution_start","toolCallId":"c1","toolName":"edit","args":{"path":"./A","edits":[]}}"#,
        r#"{"type":"tool_execution_end","toolCallId":"c1","toolName":"edit","result":{"content":[{"type":"text","text":"ok"}]},"isError":false}"#,
        r#"{"type":"tool_execution_start","toolCallId":"c2","toolName":"bash","args":{"command":"echo b > B"}}"#,
        r#"{"type":"tool_execution_end","toolCallId":"c2","toolName":"bash","result":{"content":[{"type":"text","text":""}]},"isError":false}"#,
        r#"{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"done"}],"stopReason":"stop"}}"#,
        r#"{"type":"agent_end","messages":[]}"#,
    ];
    let path = dir.join("fixture.jsonl");
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    path.display().to_string()
}

fn git_ok(dir: &std::path::Path, args: &[&str]) {
    let st = std::process::Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@t"])
        .args(args)
        .current_dir(dir)
        .status()
        .expect("git");
    assert!(st.success(), "git {args:?}");
}

fn file_nodes(graph: &GraphStore, from: &NodeId) -> Vec<(String, GraphNode)> {
    out(graph, from, EdgeType::Modifies)
        .into_iter()
        .filter_map(|n| match &n.node_type {
            NodeType::Content(c) if c.content_type == "file" => {
                Some((c.path.clone().unwrap_or_default(), n.clone()))
            }
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_try_records_files_it_changed_through_git_and_edit_calls() {
    let dir = tempfile::TempDir::new().unwrap();
    let work = tempfile::TempDir::new().unwrap();
    let w = work.path();
    git_ok(w, &["init", "-q"]);
    std::fs::write(w.join("A"), "one\n").unwrap();
    git_ok(w, &["add", "A"]);
    git_ok(w, &["commit", "-q", "-m", "init"]);
    let graph = store(&dir);
    // The fake's shell step stands in for Pi's edit tool (A) and its shell (B, .pi).
    let shell = "echo two > A; echo b > B; mkdir -p .pi; echo x > .pi/state";
    let fixture = edit_fixture(dir.path());
    let run = run_pi_direct(
        graph.clone(),
        w,
        fake_pi(&[("FAKE_PI_FIXTURE", &fixture), ("FAKE_PI_SHELL", shell)]),
        "change files",
        None,
    )
    .await
    .expect("run");
    assert!(run.ok, "{run:?}");
    let task = NodeId(run.task_id.clone().expect("task"));

    let files = file_nodes(&graph, &task);
    let mut paths: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
    paths.sort();
    assert_eq!(
        paths,
        vec![
            w.join("A").display().to_string(),
            w.join("B").display().to_string()
        ],
        "only A and B; nothing under .pi"
    );
    let node = |name: &str| {
        let want = w.join(name).display().to_string();
        files.iter().find(|(p, _)| *p == want).unwrap().1.clone()
    };
    assert_eq!(node("A").metadata["change"], "modified");
    assert_eq!(node("B").metadata["change"], "added");
    assert_eq!(node("B").metadata["source"], "git");

    // The edit call modifies A and only A.
    let agent = &out(&graph, &task, EdgeType::SpawnedBy)[0];
    let calls: Vec<GraphNode> = out(&graph, &agent.id, EdgeType::Produces)
        .into_iter()
        .filter(|n| matches!(&n.node_type, NodeType::Interaction(i) if i.role == "tool"))
        .collect();
    let by_tool = |t: &str| calls.iter().find(|n| n.metadata["tool_name"] == t).unwrap();
    let edit_targets = out(&graph, &by_tool("edit").id, EdgeType::Modifies);
    assert_eq!(edit_targets.len(), 1);
    assert_eq!(edit_targets[0].id, node("A").id);
    assert!(out(&graph, &by_tool("bash").id, EdgeType::Modifies).is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_folder_that_is_not_a_git_checkout_runs_and_records_no_files() {
    let dir = tempfile::TempDir::new().unwrap();
    let work = tempfile::TempDir::new().unwrap();
    let graph = store(&dir);
    let run = run_pi_direct(
        graph.clone(),
        work.path(),
        fake_pi(&[("FAKE_PI_SHELL", "echo b > B")]),
        "x",
        None,
    )
    .await
    .expect("run");
    assert!(run.ok, "{run:?}");
    let task = graph.get_node(&NodeId(run.task_id.expect("task"))).unwrap();
    assert!(file_nodes(&graph, &task.id).is_empty());
    assert_eq!(task.metadata["file_changes"], "unavailable");
}
