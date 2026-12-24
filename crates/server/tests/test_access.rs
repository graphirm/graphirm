//! The policy on the web app's files.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, header};
use axum::response::Response;
use tokio::sync::{RwLock, broadcast};
use tower::ServiceExt;

use graphirm_agent::AgentConfig;
use graphirm_graph::GraphStore;
use graphirm_llm::MockProvider;
use graphirm_server::types::SseEvent;
use graphirm_server::{AppState, create_router, next_test_rate_limit_shard};
use graphirm_tools::ToolRegistry;

const KEY: &str = "test-key-123";

fn state(allowed_origins: &[&str], web_dir: Option<PathBuf>) -> AppState {
    let (event_tx, _) = broadcast::channel::<SseEvent>(16);
    AppState {
        graph: Arc::new(GraphStore::open_memory().unwrap()),
        llm: Arc::new(MockProvider::fixed("test")),
        tools: Arc::new(ToolRegistry::new()),
        event_tx,
        sessions: Arc::new(RwLock::new(HashMap::new())),
        default_config: AgentConfig::default(),
        memory_retriever: None,
        web_dir,
        api_key: KEY.to_string(),
        allowed_origins: allowed_origins.iter().map(|o| o.to_string()).collect(),
        rate_limit_shard: next_test_rate_limit_shard(),
    }
}

/// A folder with a page and a script, like a built web app.
fn web_app() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("index.html"), "<html></html>").unwrap();
    std::fs::write(dir.path().join("main.js"), "console.log('ok');").unwrap();
    dir
}

async fn get(state: AppState, path: &str) -> Response {
    create_router(state)
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn the_web_app_is_sent_with_a_content_security_policy() {
    let dir = web_app();
    for path in ["/", "/main.js", "/missing"] {
        let response = get(state(&[], Some(dir.path().to_path_buf())), path).await;
        let policy = response.headers()[header::CONTENT_SECURITY_POLICY]
            .to_str()
            .unwrap();
        for part in [
            "default-src 'none'",
            "script-src 'self';",
            "connect-src 'self';",
            "frame-ancestors 'none'",
        ] {
            assert!(policy.contains(part), "{path}: {part} missing in {policy}");
        }
        assert!(!policy.contains("unsafe"), "{path}: {policy}");
    }
}
