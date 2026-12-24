//! Who can reach the API: no key without auth, no foreign origins by default, and a policy on the web app's files.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use axum::response::Response;
use tokio::sync::{RwLock, broadcast};
use tower::ServiceExt;

use graphirm_agent::AgentConfig;
use graphirm_graph::GraphStore;
use graphirm_llm::MockProvider;
use graphirm_server::types::SseEvent;
use graphirm_server::{AppState, ServerConfig, create_router, next_test_rate_limit_shard};
use graphirm_tools::ToolRegistry;

const KEY: &str = "test-key-123";
const OTHER_SITE: &str = "https://other.example";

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

/// The `Access-Control-Allow-Origin` that `origin` is given for `method`.
async fn allowed(origins: &[&str], origin: &str, method: Method) -> Option<String> {
    let request = Request::builder()
        .method(method)
        .uri("/api/sessions")
        .header(header::ORIGIN, origin)
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap();
    let response = create_router(state(origins, None))
        .oneshot(request)
        .await
        .unwrap();
    response
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
        .map(|value| value.to_str().unwrap().to_string())
}

#[tokio::test]
async fn nothing_served_without_a_key_contains_the_key() {
    let dir = web_app();
    for path in ["/api/client-config", "/api/health", "/", "/main.js"] {
        let response = get(state(&[], Some(dir.path().to_path_buf())), path).await;
        for value in response.headers().values() {
            assert!(!value.to_str().unwrap().contains(KEY), "{path}");
        }
        let body = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        assert!(!String::from_utf8_lossy(&body).contains(KEY), "{path}");
    }
}

#[tokio::test]
async fn the_client_config_route_is_gone() {
    let dir = web_app();
    let response = get(
        state(&[], Some(dir.path().to_path_buf())),
        "/api/client-config",
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = get(state(&[], None), "/api/client-config").await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn without_origins_no_other_site_is_allowed() {
    for method in [Method::GET, Method::OPTIONS] {
        assert_eq!(allowed(&[], OTHER_SITE, method).await, None);
    }
}

#[tokio::test]
async fn only_a_listed_origin_is_allowed() {
    let origins = ["https://app.example.com"];
    for method in [Method::GET, Method::OPTIONS] {
        assert_eq!(
            allowed(&origins, origins[0], method.clone()).await,
            Some(origins[0].to_string())
        );
        assert_ne!(
            allowed(&origins, OTHER_SITE, method).await.as_deref(),
            Some(OTHER_SITE)
        );
    }
}

#[tokio::test]
async fn an_unusable_origin_does_not_open_the_api() {
    for origins in [["bad\norigin"], ["*"], ["null"]] {
        assert_eq!(allowed(&origins, OTHER_SITE, Method::GET).await, None);
        assert_eq!(allowed(&origins, "null", Method::GET).await, None);
    }
}

#[test]
fn a_server_config_without_a_key_or_with_a_bad_origin_is_refused() {
    let config = |api_key: &str, origin: &str| ServerConfig {
        api_key: api_key.to_string(),
        allowed_origins: vec![origin.to_string()],
        ..ServerConfig::default()
    };
    assert!(ServerConfig::default().validate().is_err());
    assert!(config(" ", "https://app.example.com").validate().is_err());
    assert!(config(KEY, "*").validate().is_err());
    assert!(config(KEY, "https://app.example.com").validate().is_ok());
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
