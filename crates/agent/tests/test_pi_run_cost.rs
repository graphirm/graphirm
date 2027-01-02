//! P-0024: a Pi run says what it cost, and one try starts Pi once. Uses the offline fake Pi.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use graphirm_agent::config::PiConfig;
use graphirm_agent::pi_delegate::{Checks, run_pi_checked, run_pi_direct};
use graphirm_graph::edges::EdgeType;
use graphirm_graph::nodes::{GraphNode, NodeId, NodeType};
use graphirm_graph::{Direction, GraphStore};
use serde_json::{Value, json};

const FAKE_PI: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pi/fake_pi.sh");

fn fake_pi(knobs: &[(&str, &str)]) -> PiConfig {
    let mut extra_args = vec!["--fake-knob".to_string(), "FAKE_PI_DELAY_MS=0".to_string()];
    for (k, v) in knobs {
        extra_args.push("--fake-knob".to_string());
        extra_args.push(format!("{k}={v}"));
    }
    PiConfig {
        enabled: false,
        binary: FAKE_PI.to_string(),
        provider: "openrouter".to_string(),
        model: "test/model".to_string(),
        timeout_seconds: 60,
        trust_project: false,
        extra_args,
        max_result_chars: 4000,
    }
}

fn setup() -> (tempfile::TempDir, Arc<GraphStore>, PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let graph =
        Arc::new(GraphStore::open(dir.path().join("graph.db").to_str().unwrap()).expect("graph"));
    let work = dir.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    (dir, graph, work)
}

/// One finished assistant turn. `price` of `None` leaves the cost out.
fn turn(text: &str, stop: &str, tokens: u64, price: Option<f64>) -> Value {
    let content = if text.is_empty() {
        json!([{"type": "toolCall", "id": "c1", "name": "read", "arguments": {}}])
    } else {
        json!([{"type": "text", "text": text}])
    };
    let mut usage = json!({"input": tokens, "output": 0, "totalTokens": tokens});
    if let Some(price) = price {
        usage["cost"] = json!({"total": price});
    }
    json!({"type": "message_end", "message": {
        "role": "assistant", "content": content, "stopReason": stop, "usage": usage}})
}

fn fixture(dir: &Path, name: &str, events: &[Value]) -> String {
    let mut lines = vec![json!({"type": "session", "id": "s", "cwd": "/w"}).to_string()];
    lines.extend(events.iter().map(Value::to_string));
    lines.push(json!({"type": "agent_end", "willRetry": false}).to_string());
    let path = dir.join(name);
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    path.display().to_string()
}

fn out(graph: &GraphStore, id: &str, edge: EdgeType) -> Vec<GraphNode> {
    graph
        .neighbors(&NodeId(id.to_string()), Some(edge), Direction::Outgoing)
        .expect("neighbors")
}

fn pi_agent(graph: &GraphStore, task_id: &str) -> GraphNode {
    let mut agents = out(graph, task_id, EdgeType::SpawnedBy);
    assert_eq!(agents.len(), 1, "one Pi Agent");
    agents.remove(0)
}

fn assert_cost(value: &Value, expected: f64) {
    let got = value.as_f64().unwrap_or_else(|| panic!("no cost: {value}"));
    assert!((got - expected).abs() < 1e-9, "{got} is not {expected}");
}

/// Runs the fake Pi once over `events` and returns what `pi-run` prints, after checking that the
/// Pi Agent node holds the same totals.
async fn printed(events: &[Value], knobs: &[(&str, &str)], timeout: Option<Duration>) -> Value {
    let (dir, graph, work) = setup();
    let path = fixture(dir.path(), "run.jsonl", events);
    let mut all = vec![("FAKE_PI_FIXTURE", path.as_str())];
    all.extend_from_slice(knobs);
    let run = run_pi_direct(graph.clone(), &work, fake_pi(&all), "answer", timeout)
        .await
        .expect("run");
    let line = serde_json::to_value(&run).unwrap();
    let agent = pi_agent(&graph, run.task_id.as_deref().expect("a task"));
    for key in ["turns", "cost_usd", "cost_complete"] {
        assert_eq!(agent.metadata[key], line[key], "{key} differs: {line}");
    }
    line
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_turn_without_text_counts() {
    let line = printed(
        &[
            turn("", "toolUse", 100, Some(0.02)),
            turn("done", "stop", 50, Some(0.01)),
        ],
        &[],
        None,
    )
    .await;
    assert_eq!(line["ok"], true, "{line}");
    assert_eq!(line["turns"], 2, "{line}");
    assert_cost(&line["cost_usd"], 0.03);
    assert_eq!(line["cost_complete"], true, "{line}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokens_without_a_price_are_never_free() {
    // No price, and a price of 0 for a turn that used tokens.
    for price in [None, Some(0.0)] {
        let line = printed(
            &[
                turn("", "toolUse", 100, Some(0.02)),
                turn("done", "stop", 50, price),
            ],
            &[],
            None,
        )
        .await;
        assert_cost(&line["cost_usd"], 0.02);
        assert_eq!(line["cost_complete"], false, "{line}");
    }
    let line = printed(&[turn("done", "stop", 50, None)], &[], None).await;
    assert_eq!(line["cost_usd"], Value::Null, "{line}");
    assert_eq!(line["cost_complete"], false, "{line}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_pi_does_not_report_makes_the_cost_incomplete() {
    let paid = || turn("done", "stop", 50, Some(0.01));
    // A turn cut off by the provider, and a summary of a long chat: that is a model call of its own.
    let cut_off = vec![turn("", "error", 0, Some(0.0)), paid()];
    let summarised = vec![json!({"type": "compaction_start"}), paid()];
    for events in [cut_off, summarised] {
        let line = printed(&events, &[], None).await;
        assert_cost(&line["cost_usd"], 0.01);
        assert_eq!(line["cost_complete"], false, "{line}");
    }
    // A line that could not be read may have been a turn.
    let line = printed(&[paid()], &[("FAKE_PI_GARBAGE", "1")], None).await;
    assert_eq!(line["cost_complete"], false, "{line}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_run_keeps_what_is_known() {
    let line = printed(
        &[
            turn("", "toolUse", 100, Some(0.02)),
            turn("done", "stop", 50, Some(0.01)),
        ],
        &[("FAKE_PI_HANG_AT", "2")],
        Some(Duration::from_secs(2)),
    )
    .await;
    assert_eq!(line["ok"], false, "{line}");
    assert_eq!(line["turns"], 1, "{line}");
    assert_cost(&line["cost_usd"], 0.02);
    assert_eq!(line["cost_complete"], false, "{line}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_tries_are_added_up_and_failures_are_still_sent_back() {
    let (dir, graph, work) = setup();
    let first = fixture(
        dir.path(),
        "first.jsonl",
        &[
            turn("", "toolUse", 100, Some(0.02)),
            turn("first", "stop", 50, Some(0.01)),
        ],
    );
    let second = fixture(
        dir.path(),
        "second.jsonl",
        &[turn("second", "stop", 50, Some(0.04))],
    );
    let (seq, log) = (dir.path().join("seq.txt"), dir.path().join("spawns.txt"));
    std::fs::write(&seq, format!("{first}\n{second}\n")).unwrap();
    let run = run_pi_checked(
        graph.clone(),
        &work,
        fake_pi(&[
            ("FAKE_PI_FIXTURE_SEQ", &seq.display().to_string()),
            ("FAKE_PI_SPAWN_LOG", &log.display().to_string()),
        ]),
        "answer",
        None,
        Checks {
            targets: vec![],
            // Fails once, then passes.
            test: Some("test -f seen || { touch seen; exit 1; }".into()),
            retries: 2,
        },
    )
    .await
    .expect("run");
    let line = serde_json::to_value(&run).unwrap();
    assert_eq!(line["ok"], true, "{line}");
    assert_eq!(line["tries"], 2, "{line}");
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 2);
    assert_eq!(line["turns"], 3, "{line}");
    assert_cost(&line["cost_usd"], 0.07);
    assert_eq!(line["cost_complete"], true, "{line}");
    // Each try keeps its own totals in the graph.
    let agent = pi_agent(&graph, line["task_id"].as_str().unwrap());
    assert_cost(&agent.metadata["cost_usd"], 0.04);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reply_that_is_not_a_page_does_not_start_pi_again() {
    let (dir, graph, work) = setup();
    let path = fixture(
        dir.path(),
        "markdown.jsonl",
        &[turn(
            "# What I did\n\nI changed one file.\n\n- It works.",
            "stop",
            50,
            Some(0.01),
        )],
    );
    let log = dir.path().join("spawns.txt");
    let run = run_pi_direct(
        graph.clone(),
        &work,
        fake_pi(&[
            ("FAKE_PI_FIXTURE", &path),
            ("FAKE_PI_SPAWN_LOG", &log.display().to_string()),
        ]),
        "answer",
        None,
    )
    .await
    .expect("run");
    assert!(run.ok, "{run:?}");
    assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 1);
    let agent = pi_agent(&graph, run.task_id.as_deref().unwrap());
    let replies: Vec<GraphNode> = out(&graph, &agent.id.0, EdgeType::Produces)
        .into_iter()
        .filter(|n| matches!(&n.node_type, NodeType::Interaction(i) if i.role == "assistant"))
        .collect();
    assert_eq!(replies.len(), 1);
    assert_eq!(replies[0].metadata["pieces_source"], "markdown");
    assert!(!out(&graph, &replies[0].id.0, EdgeType::Contains).is_empty());
}
