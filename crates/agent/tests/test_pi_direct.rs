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
