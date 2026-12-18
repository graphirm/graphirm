//! B-0004: cutting an HTML reply whose parts hold multi-byte text (an em dash) used to panic with
//! "byte index is not a char boundary", and the reply was left uncut.

use graphirm_agent::pi_delegate::pieces::cut_html_index;

#[test]
fn cut_html_index_handles_an_em_dash_in_a_part() {
    let html = r##"<nav id="index"><ul>
<li><a href="#ran">1.0.0 [result] What ran</a></li>
</ul></nav>
<section id="ran" class="result">
<h2>1.0.0 What ran</h2>
<p data-n="1.0.1">1.0.1 Fixed the validator — all 126 tests pass.</p>
</section>"##;
    let pieces = cut_html_index(html).expect("cut");
    assert_eq!(pieces.len(), 1);
    assert!(pieces[0].items[0].text.contains("all 126 tests pass"));
    assert_eq!(
        &html[pieces[0].end - "</section>".len()..pieces[0].end],
        "</section>"
    );
}
