//! B-0006: the reply contract appended to Pi's task says the HTML is the final message, not a file. Pi had
//! written its reply to `reply.html` in the work folder, which an independent reviewer then failed as an
//! unasked file.

use graphirm_agent::pi_delegate::HTML_PIECE_INDEX_CONTRACT;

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
