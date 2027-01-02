//! P-0024: `graphirm knowledge` finds the newest notes by name, and says when its limit left some out.

use clap::Parser;
use graphirm_graph::GraphStore;
use graphirm_graph::nodes::{GraphNode, KnowledgeData, NodeType};
use serde_json::{Value, json};

use super::knowledge::answer;
use crate::{Cli, Commands};

#[derive(Debug)]
struct Output {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Runs `graphirm knowledge <args>` on `store`.
fn knowledge(store: &GraphStore, args: &[&str]) -> Output {
    let words = ["graphirm", "knowledge"].iter().chain(args);
    let cli = Cli::try_parse_from(words).expect("valid arguments");
    let Commands::Knowledge { action } = cli.command else {
        panic!("not a knowledge command");
    };
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    answer(action, store, &mut stdout, &mut stderr).expect("answer");
    Output { stdout, stderr }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The summaries in a `--json` answer.
fn summaries(out: &Output) -> Vec<String> {
    let notes: Vec<Value> = serde_json::from_slice(&out.stdout).expect("valid JSON");
    notes
        .iter()
        .map(|n| n["summary"].as_str().unwrap().to_string())
        .collect()
}

/// 60 pinned notes, oldest first, most of them about `src/a.py`, and one that is not pinned.
fn sixty_notes() -> GraphStore {
    let store = GraphStore::open_memory().unwrap();
    let pin = |entity: &str, entity_type: &str, summary: String, pinned: bool| {
        let mut node = GraphNode::new(NodeType::Knowledge(KnowledgeData {
            entity: entity.to_string(),
            entity_type: entity_type.to_string(),
            summary,
            confidence: 1.0,
        }));
        node.metadata = json!({ "pinned": pinned });
        store.add_node(node).unwrap();
    };
    for i in 1..=57 {
        pin("src/a.py", "lesson", format!("note {i}"), true);
    }
    pin("src/b.py", "lesson", "other file".to_string(), true);
    pin("src/a.py", "convention", "a rule".to_string(), true);
    pin("src/a.py", "lesson", "the newest".to_string(), true);
    pin("src/a.py", "lesson", "not pinned".to_string(), false);
    store
}

#[test]
fn about_finds_the_newest_notes_for_a_name() {
    let db = sixty_notes();

    let out = knowledge(
        &db,
        &[
            "about",
            "--entity-type",
            "lesson",
            "--limit",
            "2",
            "--json",
            "--",
            "src/a.py",
        ],
    );
    assert_eq!(summaries(&out), ["the newest", "note 57"]);
    assert!(text(&out.stderr).contains("--limit"), "says more exist");

    // Without a type every kind counts; several names may be given.
    let out = knowledge(
        &db,
        &["about", "--limit", "3", "--json", "src/a.py", "src/b.py"],
    );
    assert_eq!(summaries(&out), ["the newest", "a rule", "other file"]);

    // Part of a name is not the name.
    let out = knowledge(&db, &["about", "--json", "a.py"]);
    assert!(summaries(&out).is_empty());

    let out = knowledge(&db, &["about", "src/b.py"]);
    assert!(text(&out.stdout).contains("[lesson] src/b.py: other file"));
    assert!(out.stderr.is_empty(), "{}", text(&out.stderr));
}

#[test]
fn list_says_what_its_limit_left_out() {
    let db = sixty_notes();

    let out = knowledge(&db, &["list"]);
    assert!(text(&out.stdout).contains("note 50"));
    assert!(text(&out.stderr).contains("10 newer"), "{out:?}");

    let out = knowledge(&db, &["list", "--json"]);
    assert_eq!(summaries(&out).len(), 50);
    assert!(text(&out.stderr).contains("10 newer"), "{out:?}");

    let out = knowledge(&db, &["list", "--limit", "60"]);
    assert!(text(&out.stdout).contains("the newest"));
    assert!(out.stderr.is_empty(), "{}", text(&out.stderr));
}

#[test]
fn an_empty_list_is_still_json() {
    let db = GraphStore::open_memory().unwrap();
    assert!(summaries(&knowledge(&db, &["list", "--json"])).is_empty());
}
