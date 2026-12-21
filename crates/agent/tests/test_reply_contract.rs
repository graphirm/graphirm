//! B-0007: the contract also says a section's class is its kind word and that data-src is `file:PATH` or
//! `tool:NAME`, and Pi gets an example page that cuts cleanly. A real Pi run wrote sections with no class and
//! bare-path data-src, so no evidence links resolved.
//!
//! B-0006: the reply contract appended to Pi's task says the HTML is the final message, not a file. Pi had
//! written its reply to `reply.html` in the work folder, which an independent reviewer then failed as an
//! unasked file.

use graphirm_agent::knowledge::reply_pieces::loop_contract;
use graphirm_agent::pi_delegate::pieces::cut_html_index;
use graphirm_agent::pi_delegate::{HTML_PIECE_INDEX_CONTRACT, pi_task_contract};

#[test]
fn the_reply_contract_says_the_html_is_the_final_message_not_a_file() {
    let c = HTML_PIECE_INDEX_CONTRACT;
    assert!(c.contains("Reply with only HTML."), "{c}");
    assert!(
        c.contains("The HTML is your final message in this chat."),
        "{c}"
    );
    assert!(c.contains("Never write it to a file"), "{c}");
    assert!(c.contains("no reply.html"), "{c}");
    // It comes right after the first rule, before the section rules.
    let first = c.find("Reply with only HTML.").unwrap();
    let where_to = c.find("final message").unwrap();
    let kinds = c.find("Each section has exactly one kind.").unwrap();
    assert!(first < where_to && where_to < kinds);
}

#[test]
fn the_pi_contract_teaches_class_is_the_kind_and_the_data_src_forms() {
    let c = pi_task_contract();
    assert!(c.contains("class set to its kind word alone"), "{c}");
    assert!(c.contains("file:PATH"), "{c}");
    assert!(c.contains("tool:NAME"), "{c}");
    assert!(c.contains("relative to the work folder"), "{c}");

    // The example page in it cuts, and every statement and result line cites file: or tool:.
    let start = c.rfind("<nav id=\"index\">").expect("example page");
    let end = c.rfind("</section>").expect("example page end") + "</section>".len();
    let pieces = cut_html_index(&c[start..end]).expect("example page cuts");
    assert!(!pieces.is_empty());
    let mut cited = 0;
    for piece in &pieces {
        let label = piece.kind.as_label();
        if label == "statement" || label == "result" {
            for item in &piece.items {
                let src = item.src.as_deref().expect("statement/result has data-src");
                assert!(
                    src.starts_with("file:") || src.starts_with("tool:"),
                    "{src}"
                );
                cited += 1;
            }
        }
    }
    assert!(cited >= 2, "{cited}");
    assert!(!c.contains("graph_query"), "Pi has no graph_query");
}

#[test]
fn the_loop_contract_is_the_contract_plus_the_page_and_the_graph_query_sentence() {
    let l = loop_contract();
    assert!(l.starts_with(HTML_PIECE_INDEX_CONTRACT));
    assert!(l.starts_with(&pi_task_contract()));
    assert!(l.contains("graph_query"));
    assert!(l.ends_with("Never guess an id.\n"), "{l}");
}
