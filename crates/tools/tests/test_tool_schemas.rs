//! B-0005: OpenAI models refuse a function whose parameters are not a plain object schema: no `oneOf`, `anyOf`,
//! `allOf`, `enum`, `const` or `not` at the top level. graph_query had a top-level `allOf`, so every agent turn
//! with an OpenAI model failed with 400 "Invalid schema for function 'graph_query'".

use graphirm_tools::Tool;
use graphirm_tools::graph_query::GraphQueryTool;

const REFUSED_AT_TOP: [&str; 6] = ["oneOf", "anyOf", "allOf", "enum", "const", "not"];

fn assert_openai_accepts(name: &str, params: &serde_json::Value) {
    assert_eq!(
        params["type"], "object",
        "{name}: parameters must be an object schema"
    );
    for key in REFUSED_AT_TOP {
        assert!(
            params.get(key).is_none(),
            "{name}: top-level `{key}` is refused by OpenAI models"
        );
    }
}

#[test]
fn graph_query_schema_is_accepted_by_openai_models() {
    let params = GraphQueryTool::new().parameters();
    assert_openai_accepts("graph_query", &params);
    // The bfs requirement is still stated where the model reads it.
    let node_id = params["properties"]["node_id"]["description"]
        .as_str()
        .unwrap();
    let depth = params["properties"]["depth"]["description"]
        .as_str()
        .unwrap();
    assert!(node_id.contains("required for bfs mode"), "{node_id}");
    assert!(depth.contains("required for bfs mode"), "{depth}");
}
