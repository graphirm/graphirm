//! A destructive tool call waits for a human, and any client can find and answer it.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::sync::{RwLock, broadcast};
use tower::ServiceExt;

use graphirm_agent::AgentConfig;
use graphirm_graph::GraphStore;
use graphirm_llm::{MockProvider, MockResponse};
use graphirm_server::{AppState, create_router, next_test_rate_limit_shard};
use graphirm_tools::{Tool, ToolContext, ToolError, ToolOutput, ToolRegistry};

/// Stands in for `bash`: counts its runs and keeps the last arguments.
#[derive(Default)]
struct FakeBash {
    runs: AtomicUsize,
    last: std::sync::Mutex<Value>,
}

#[async_trait]
impl Tool for FakeBash {
    fn name(&self) -> &str {
        "bash"
    }
    fn description(&self) -> &str {
        "fake"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object"})
    }
    async fn execute(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        *self.last.lock().unwrap() = args;
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput::success("ran"))
    }
}

struct Server {
    app: axum::Router,
    bash: Arc<FakeBash>,
    session: String,
}

impl Server {
    /// A server without auto-approve, and one session that was asked to run `bash`.
    async fn with_a_bash_call() -> Self {
        let bash = Arc::new(FakeBash::default());
        let mut tools = ToolRegistry::new();
        tools.register(bash.clone());
        let llm = MockProvider::new(vec![
            MockResponse::tool_call("call_1", "bash", json!({"command": "ls"})),
            MockResponse::text("done"),
        ]);
        let app = create_router(AppState {
            graph: Arc::new(GraphStore::open_memory().unwrap()),
            llm: Arc::new(llm),
            tools: Arc::new(tools),
            event_tx: broadcast::channel(256).0,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            default_config: AgentConfig {
                pre_completion_verify: false,
                default_auto_approve: false,
                ..AgentConfig::default()
            },
            memory_retriever: None,
            web_dir: None,
            api_key: String::new(),
            allowed_origins: vec![],
            rate_limit_shard: next_test_rate_limit_shard(),
        });
        let mut server = Self {
            app,
            bash,
            session: String::new(),
        };
        let (status, created) = server.post("/api/sessions", json!({})).await;
        assert_eq!(status, StatusCode::CREATED);
        assert!(created.get("pending_approval").is_none());
        server.session = created["id"].as_str().unwrap().to_string();
        let prompt = format!("/api/sessions/{}/prompt", server.session);
        let (status, body) = server.post(&prompt, json!({"content": "go"})).await;
        assert!(status.is_success(), "{status}: {body}");
        server
    }

    async fn send(&self, request: Request<Body>) -> (StatusCode, Value) {
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    async fn post(&self, uri: &str, body: Value) -> (StatusCode, Value) {
        let request = Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.send(request).await
    }

    async fn get(&self, uri: &str) -> Value {
        self.send(Request::get(uri).body(Body::empty()).unwrap())
            .await
            .1
    }

    async fn answer(&self, body: Value) -> StatusCode {
        let uri = format!("/api/graph/{}/node/call_1/action", self.session);
        self.post(&uri, body).await.0
    }

    fn runs(&self) -> usize {
        self.bash.runs.load(Ordering::SeqCst)
    }

    /// Read the session until it looks as expected.
    async fn wait_for(&self, what: &str, expected: impl Fn(&Value) -> bool) -> Value {
        let uri = format!("/api/sessions/{}", self.session);
        let mut session = Value::Null;
        for _ in 0..500 {
            session = self.get(&uri).await;
            if expected(&session) {
                return session;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("session never showed {what}: {session}");
    }

    async fn wait_for_the_request(&self) -> Value {
        self.wait_for("a waiting approval", |s| {
            s.get("pending_approval").is_some()
        })
        .await["pending_approval"]
            .clone()
    }

    async fn wait_for_the_end(&self) {
        self.wait_for("its end", |s| {
            s["status"] == "completed" || s["status"] == "idle"
        })
        .await;
    }
}

#[tokio::test]
async fn without_auto_approve_bash_waits_until_it_is_approved() {
    let server = Server::with_a_bash_call().await;
    let request = server.wait_for_the_request().await;
    assert_eq!(
        request,
        json!({"node_id": "call_1", "tool_name": "bash", "arguments": {"command": "ls"}, "is_pause": false})
    );
    assert_eq!(server.runs(), 0);
    let list = server.get("/api/sessions").await;
    assert_eq!(list[0]["pending_approval"], request);

    assert_eq!(
        server.answer(json!({"action": "approve"})).await,
        StatusCode::NO_CONTENT
    );
    server.wait_for_the_end().await;
    assert_eq!(server.runs(), 1);
    let session = server
        .get(&format!("/api/sessions/{}", server.session))
        .await;
    assert!(session.get("pending_approval").is_none());
}

#[tokio::test]
async fn an_aborted_session_no_longer_reports_a_waiting_approval() {
    let server = Server::with_a_bash_call().await;
    server.wait_for_the_request().await;
    let abort = format!("/api/sessions/{}/abort", server.session);
    assert!(server.post(&abort, json!({})).await.0.is_success());
    server
        .wait_for("no waiting approval", |s| {
            s.get("pending_approval").is_none()
        })
        .await;
    assert_eq!(server.runs(), 0);
}

#[tokio::test]
async fn modify_runs_the_changed_arguments() {
    let server = Server::with_a_bash_call().await;
    server.wait_for_the_request().await;
    let changed = json!({"command": "pwd"});
    let body = json!({"action": "modify", "modified_args": changed});
    assert_eq!(server.answer(body).await, StatusCode::NO_CONTENT);
    server.wait_for_the_end().await;
    assert_eq!(server.runs(), 1);
    assert_eq!(*server.bash.last.lock().unwrap(), changed);
}

/// Approving would run the original arguments, which is not what the human asked for.
#[tokio::test]
async fn approve_with_changed_arguments_is_refused() {
    let server = Server::with_a_bash_call().await;
    server.wait_for_the_request().await;
    let body = json!({"action": "approve", "modified_args": {"command": "pwd"}});
    assert_eq!(server.answer(body).await, StatusCode::BAD_REQUEST);
    server.wait_for_the_request().await;
    assert_eq!(server.runs(), 0);
}
