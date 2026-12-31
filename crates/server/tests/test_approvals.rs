//! A destructive tool call waits for a human, and any client can find and answer it.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use tokio::sync::{RwLock, broadcast};
use tower::ServiceExt;

use graphirm_agent::AgentConfig;
use graphirm_graph::GraphStore;
use graphirm_llm::ollama::OllamaProvider;
use graphirm_llm::{LlmProvider, MockProvider, MockResponse};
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
        let output = format!("ran {}", args["command"].as_str().unwrap_or_default());
        *self.last.lock().unwrap() = args;
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput::success(output))
    }
}

struct Server {
    app: axum::Router,
    bash: Arc<FakeBash>,
    session: String,
}

impl Server {
    /// A server with default settings, and one session that was asked to run `bash`.
    async fn with_a_bash_call() -> Self {
        Self::with_llm(MockProvider::new(vec![
            MockResponse::tool_call("call_1", "bash", json!({"command": "ls"})),
            MockResponse::text("done"),
        ]))
        .await
    }

    /// A server with default settings that asks `llm`, and one session with a first prompt.
    async fn with_llm(llm: impl LlmProvider + 'static) -> Self {
        let bash = Arc::new(FakeBash::default());
        let mut tools = ToolRegistry::new();
        tools.register(bash.clone());
        let app = create_router(AppState {
            graph: Arc::new(GraphStore::open_memory().unwrap()),
            llm: Arc::new(llm),
            tools: Arc::new(tools),
            event_tx: broadcast::channel(256).0,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            default_config: AgentConfig {
                pre_completion_verify: false,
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
        server.prompt().await;
        server
    }

    async fn prompt(&self) {
        let prompt = format!("/api/sessions/{}/prompt", self.session);
        let (status, body) = self.post(&prompt, json!({"content": "go"})).await;
        assert!(status.is_success(), "{status}: {body}");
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
        self.answer_call("call_1", body).await
    }

    async fn answer_call(&self, call: &str, body: Value) -> StatusCode {
        let uri = format!("/api/graph/{}/node/{call}/action", self.session);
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
async fn with_default_settings_bash_waits_until_it_is_approved() {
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

/// Stands in for Ollama: sends the given messages in turn, and keeps the requests it received.
async fn fake_ollama(replies: Vec<Value>) -> (OllamaProvider, Arc<std::sync::Mutex<Vec<Value>>>) {
    let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
    let kept = requests.clone();
    let chat = move |body: String| async move {
        let mut requests = kept.lock().unwrap();
        let message = replies[requests.len()].clone();
        requests.push(serde_json::from_str(&body).unwrap());
        Json(json!({
            "model": "fake", "created_at": "2026-01-01T00:00:00Z", "done": true, "message": message,
        }))
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().route("/api/chat", post(chat));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (OllamaProvider::with_base_url(&url).unwrap(), requests)
}

/// Ollama gives tool calls no ID, so Graphirm must: the approval and the result are both found by it (B-0012).
#[tokio::test]
async fn ollama_calls_to_one_tool_are_answered_one_by_one_and_keep_their_results() {
    let calls = |commands: &[&str]| {
        let calls: Vec<Value> = commands
            .iter()
            .map(|c| json!({"function": {"name": "bash", "arguments": {"command": c}}}))
            .collect();
        json!({"role": "assistant", "content": "", "tool_calls": calls})
    };
    let done = json!({"role": "assistant", "content": "done"});
    let (llm, requests) = fake_ollama(vec![
        calls(&["one", "two"]),
        done.clone(),
        calls(&["three"]),
        done,
    ])
    .await;
    let server = Server::with_llm(llm).await;
    let approve = json!({"action": "approve"});

    let first = server.wait_for_the_request().await;
    assert_eq!(first["arguments"]["command"], "one");
    let first = first["node_id"].as_str().unwrap();
    assert_eq!(
        server.answer_call(first, approve.clone()).await,
        StatusCode::NO_CONTENT
    );
    let session = server
        .wait_for("the second request", |s| {
            s["pending_approval"]["arguments"]["command"] == "two"
        })
        .await;
    // A late second click on the first card must not run the second command.
    assert_eq!(
        server.answer_call(first, approve.clone()).await,
        StatusCode::NOT_FOUND
    );
    assert_eq!(server.runs(), 1);
    let second = session["pending_approval"]["node_id"].as_str().unwrap();
    assert_eq!(
        server.answer_call(second, approve.clone()).await,
        StatusCode::NO_CONTENT
    );
    server.wait_for_the_end().await;

    server.prompt().await;
    let third = server.wait_for_the_request().await;
    let third = third["node_id"].as_str().unwrap();
    assert_eq!(
        server.answer_call(third, approve).await,
        StatusCode::NO_CONTENT
    );
    server
        .wait_for("three runs and its end", |s| {
            server.runs() == 3 && (s["status"] == "completed" || s["status"] == "idle")
        })
        .await;

    // What Ollama is sent: each result follows its own call, under the tool's name and not our ID.
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    let mut sent = Vec::new();
    for message in requests[3]["messages"].as_array().unwrap() {
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            let command = call["function"]["arguments"]["command"].as_str().unwrap();
            sent.push(format!("call {command}"));
        }
        if message["role"] == "tool" {
            let (name, content) = (&message["tool_name"], &message["content"]);
            sent.push(format!(
                "{}: {}",
                name.as_str().unwrap(),
                content.as_str().unwrap()
            ));
        }
    }
    assert_eq!(
        sent,
        [
            "call one",
            "call two",
            "bash: ran one",
            "bash: ran two",
            "call three",
            "bash: ran three"
        ]
    );
}
