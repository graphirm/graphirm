//! P-0015: `run_pi_checked` (behind `graphirm pi-run --targets/--test/--retries`) names the covering
//! tests, runs the test command after Pi and sends failures back. Uses the offline fake Pi.

use std::path::Path;
use std::sync::Arc;

use graphirm_agent::config::PiConfig;
use graphirm_agent::pi_delegate::{Checks, covering_tests, is_test_path, run_pi_checked};
use graphirm_graph::edges::EdgeType;
use graphirm_graph::nodes::{GraphNode, NodeId, NodeType};
use graphirm_graph::{Direction, GraphStore};

const FAKE_PI: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pi/fake_pi.sh");

fn fake_pi() -> PiConfig {
    PiConfig {
        enabled: false,
        binary: FAKE_PI.to_string(),
        provider: "openrouter".to_string(),
        model: "test/model".to_string(),
        timeout_seconds: 60,
        trust_project: false,
        extra_args: vec!["--fake-knob".to_string(), "FAKE_PI_DELAY_MS=0".to_string()],
        max_result_chars: 4000,
    }
}

fn out(graph: &GraphStore, id: &NodeId, edge: EdgeType) -> Vec<GraphNode> {
    graph
        .neighbors(id, Some(edge), Direction::Outgoing)
        .expect("neighbors")
}

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

/// The tasks Pi was given, oldest first.
fn requests(graph: &GraphStore, director: &str) -> Vec<String> {
    let mut nodes = out(graph, &NodeId(director.to_string()), EdgeType::Produces);
    nodes.sort_by_key(|n| n.created_at);
    nodes
        .into_iter()
        .map(|n| match n.node_type {
            NodeType::Interaction(i) => i.content,
            other => panic!("request is {}", other.type_name()),
        })
        .collect()
}

/// Exit codes of the recorded test runs, one per try, oldest first.
fn test_runs(graph: &GraphStore, director: &str) -> Vec<Option<i64>> {
    let mut tasks = out(graph, &NodeId(director.to_string()), EdgeType::DelegatesTo);
    tasks.sort_by_key(|n| n.created_at);
    tasks
        .iter()
        .flat_map(|t| out(graph, &t.id, EdgeType::Produces))
        .filter_map(|n| match &n.node_type {
            NodeType::Content(c) if c.content_type == "test_run" => {
                Some(n.metadata["exit_code"].as_i64())
            }
            _ => None,
        })
        .collect()
}

fn setup() -> (tempfile::TempDir, Arc<GraphStore>, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let graph =
        Arc::new(GraphStore::open(dir.path().join("graph.db").to_str().unwrap()).expect("graph"));
    let work = dir.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    (dir, graph, work)
}

#[test]
fn test_files_are_told_apart_by_name() {
    assert!(is_test_path("pkg/test_thing.py"));
    assert!(is_test_path("internal/keys/models_test.go"));
    assert!(is_test_path("tests/helpers.rs"));
    assert!(!is_test_path("pkg/thing.py"));
    assert!(!is_test_path("pkg/contest.py"));
}

#[test]
fn covering_tests_name_a_target_and_nearby_ones_come_first() {
    let dir = tempfile::TempDir::new().unwrap();
    let w = dir.path();
    write(w, "pkg/thing.py", "def run(): pass\n");
    write(w, "pkg/test_thing.py", "from pkg.thing import run\n");
    write(w, "pkg/test_other.py", "import os\n");
    write(w, "tests/test_far.py", "import pkg.thing\n");
    write(w, "a/test_also.py", "# thing\n");
    write(w, ".hidden/test_thing.py", "thing\n");
    write(w, "node_modules/x/test_thing.py", "thing\n");
    let found = covering_tests(
        w,
        &["pkg/thing.py".to_string(), "pkg/test_thing.py".to_string()],
    );
    assert_eq!(
        found,
        ["pkg/test_thing.py", "a/test_also.py", "tests/test_far.py"]
    );
    // Only test targets, or none: nothing to look for.
    assert!(covering_tests(w, &["pkg/test_thing.py".to_string()]).is_empty());
    assert!(covering_tests(w, &[]).is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn covering_tests_and_the_test_command_are_in_the_task() {
    let (_dir, graph, w) = setup();
    write(&w, "pkg/thing.py", "x = 1\n");
    write(&w, "pkg/test_thing.py", "import pkg.thing\n");
    let run = run_pi_checked(
        graph.clone(),
        &w,
        fake_pi(),
        "make hello.txt",
        None,
        Checks {
            targets: vec!["pkg/thing.py".into()],
            test: Some("true".into()),
            retries: 2,
        },
    )
    .await
    .expect("run");
    assert!(run.run.ok, "{run:?}");
    assert_eq!((run.tries, run.tests_passed), (1, Some(true)));
    assert_eq!(run.covering_tests, ["pkg/test_thing.py"]);
    let asked = requests(&graph, &run.run.director_id);
    assert_eq!(asked.len(), 1);
    assert!(asked[0].starts_with("make hello.txt"), "{}", asked[0]);
    assert!(asked[0].contains("- pkg/test_thing.py"), "{}", asked[0]);
    assert!(
        asked[0].contains("The test command, which works in this folder: true"),
        "{}",
        asked[0]
    );
    assert_eq!(test_runs(&graph, &run.run.director_id), [Some(0)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failing_test_run_is_sent_back_and_the_second_try_passes() {
    let (_dir, graph, w) = setup();
    let cmd =
        "if [ -f .ok ]; then exit 0; fi; touch .ok; printf 'Assertion%s\\n' Error:boom; exit 1";
    let run = run_pi_checked(
        graph.clone(),
        &w,
        fake_pi(),
        "make hello.txt",
        None,
        Checks {
            targets: vec![],
            test: Some(cmd.into()),
            retries: 2,
        },
    )
    .await
    .expect("run");
    assert!(run.run.ok, "{run:?}");
    assert_eq!((run.tries, run.tests_passed), (2, Some(true)));
    let asked = requests(&graph, &run.run.director_id);
    assert_eq!(asked.len(), 2);
    assert!(!asked[0].contains("AssertionError:boom"), "{}", asked[0]);
    assert!(asked[1].starts_with("make hello.txt"), "{}", asked[1]);
    assert!(asked[1].contains("AssertionError:boom"), "{}", asked[1]);
    assert!(
        asked[1].contains("Do not delete, skip or weaken any test"),
        "{}",
        asked[1]
    );
    assert_eq!(test_runs(&graph, &run.run.director_id), [Some(1), Some(0)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retries_stop_at_the_limit_and_the_run_is_not_ok() {
    let (_dir, graph, w) = setup();
    let run = run_pi_checked(
        graph.clone(),
        &w,
        fake_pi(),
        "make hello.txt",
        None,
        Checks {
            targets: vec![],
            test: Some("echo still broken; exit 3".into()),
            retries: 1,
        },
    )
    .await
    .expect("run");
    assert!(!run.run.ok, "{run:?}");
    assert_eq!((run.tries, run.tests_passed), (2, Some(false)));
    assert_eq!(test_runs(&graph, &run.run.director_id), [Some(3), Some(3)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_checks_the_task_goes_to_pi_unchanged() {
    let (_dir, graph, w) = setup();
    let run = run_pi_checked(
        graph.clone(),
        &w,
        fake_pi(),
        "make hello.txt",
        None,
        Checks::default(),
    )
    .await
    .expect("run");
    assert!(run.run.ok, "{run:?}");
    assert_eq!((run.tries, run.tests_passed), (1, None));
    assert!(run.covering_tests.is_empty());
    assert_eq!(requests(&graph, &run.run.director_id), ["make hello.txt"]);
    assert!(test_runs(&graph, &run.run.director_id).is_empty());
}
