use std::collections::HashMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::Stream;
use futures::stream;
use rig::client::{CompletionClient, Nothing};
use rig::completion::CompletionModel;
use rig::message::{AssistantContent, Message};
use rig::providers::ollama;

use crate::anthropic::{convert_messages_to_rig, split_system_and_chat};
use crate::error::LlmError;
use crate::provider::{
    CompletionConfig, ContentPart, LlmMessage, LlmProvider, LlmResponse, StopReason,
};
use crate::stream::{StreamEvent, TokenUsage};
use crate::tool::ToolDefinition;

pub struct OllamaProvider {
    client: ollama::Client,
}

impl OllamaProvider {
    /// Connect to Ollama at the default localhost address.
    pub fn new() -> Result<Self, LlmError> {
        let client = ollama::Client::new(Nothing).map_err(|e| LlmError::provider(e.to_string()))?;
        Ok(Self { client })
    }

    /// Connect to Ollama at a custom base URL (e.g. `http://spoke-ip:11434`).
    /// Falls back to the `OLLAMA_HOST` env var, then `http://localhost:11434`.
    pub fn from_env() -> Result<Self, LlmError> {
        let host =
            std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://localhost:11434".to_string());
        Self::with_base_url(&host)
    }

    /// Connect to Ollama at `host`, whatever the environment says.
    pub fn with_base_url(host: &str) -> Result<Self, LlmError> {
        let client = ollama::Client::builder()
            .api_key(Nothing)
            .base_url(host)
            .build()
            .map_err(|e| LlmError::provider(e.to_string()))?;

        Ok(Self { client })
    }
}

impl Default for OllamaProvider {
    fn default() -> Self {
        Self::new().expect("Failed to create default OllamaProvider")
    }
}

/// An ID that no other tool call has. Ollama sends none, and rig fills in the tool's name, which every call to
/// that tool shares. The count separates the calls of this process; the time separates them from the calls that
/// a stored session made before a restart.
fn new_call_id() -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    format!("call_{nanos:x}_{count:x}")
}

/// Ollama wants the tool's name with a result, and rig sends the result's ID in its place. So put the name of the
/// call that each result answers there. A result without a known call keeps its ID.
fn name_tool_results(mut messages: Vec<LlmMessage>) -> Vec<LlmMessage> {
    let mut names: HashMap<String, String> = HashMap::new();
    for part in messages.iter_mut().flat_map(|m| m.content.iter_mut()) {
        match part {
            ContentPart::ToolCall { id, name, .. } => {
                names.insert(id.clone(), name.clone());
            }
            ContentPart::ToolResult { id, .. } => {
                if let Some(name) = names.get(id) {
                    id.clone_from(name);
                }
            }
            _ => {}
        }
    }
    messages
}

fn convert_response<T>(response: rig::completion::CompletionResponse<T>) -> LlmResponse {
    let mut content: Vec<ContentPart> = Vec::new();
    let mut has_tool_calls = false;

    for item in response.choice.iter() {
        match item {
            AssistantContent::Text(t) => {
                content.push(ContentPart::text(t.text.clone()));
            }
            AssistantContent::ToolCall(tc) => {
                has_tool_calls = true;
                content.push(ContentPart::tool_call(
                    new_call_id(),
                    tc.function.name.clone(),
                    tc.function.arguments.clone(),
                ));
            }
            AssistantContent::Reasoning(_) | AssistantContent::Image(_) => {}
        }
    }

    let usage = TokenUsage {
        input_tokens: response.usage.input_tokens as u32,
        output_tokens: response.usage.output_tokens as u32,
        cache_read_tokens: None,
        cache_write_tokens: None,
    };

    let stop_reason = if has_tool_calls {
        StopReason::ToolUse
    } else {
        StopReason::EndTurn
    };

    LlmResponse {
        content,
        usage,
        stop_reason,
    }
}

#[async_trait]
impl LlmProvider for OllamaProvider {
    async fn complete(
        &self,
        messages: Vec<LlmMessage>,
        tools: &[ToolDefinition],
        config: &CompletionConfig,
    ) -> Result<LlmResponse, LlmError> {
        let (preamble, chat) = split_system_and_chat(messages);
        let rig_tools: Vec<rig::completion::ToolDefinition> =
            tools.iter().cloned().map(Into::into).collect();

        let rig_messages = convert_messages_to_rig(name_tool_results(chat));

        let (history, prompt) = if rig_messages.is_empty() {
            (vec![], Message::user(""))
        } else {
            let mut history = rig_messages;
            let prompt = history.pop().unwrap();
            (history, prompt)
        };

        let model: ollama::CompletionModel = self.client.completion_model(&config.model);
        let mut builder = model.completion_request(prompt).tools(rig_tools);

        if let Some(p) = preamble {
            builder = builder.preamble(p);
        }
        for msg in history {
            builder = builder.message(msg);
        }
        if let Some(max_tokens) = config.max_tokens {
            builder = builder.max_tokens(max_tokens as u64);
        }
        if let Some(temp) = config.temperature {
            builder = builder.temperature(temp as f64);
        }

        let request = builder.build();
        let response = model
            .completion(request)
            .await
            .map_err(|e| LlmError::provider(e.to_string()))?;

        Ok(convert_response(response))
    }

    async fn stream(
        &self,
        messages: Vec<LlmMessage>,
        tools: &[ToolDefinition],
        config: &CompletionConfig,
    ) -> Result<Pin<Box<dyn Stream<Item = StreamEvent> + Send>>, LlmError> {
        let response = self.complete(messages, tools, config).await?;
        let mut events: Vec<StreamEvent> = Vec::new();

        for part in &response.content {
            match part {
                ContentPart::Text { text } => {
                    let chunks: Vec<String> = text
                        .as_bytes()
                        .chunks(10)
                        .map(|b| String::from_utf8_lossy(b).to_string())
                        .collect();
                    for chunk in chunks {
                        events.push(StreamEvent::text_delta(chunk));
                    }
                }
                ContentPart::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    events.push(StreamEvent::tool_call_start(id.clone(), name.clone()));
                    events.push(StreamEvent::tool_call_delta(
                        id.clone(),
                        serde_json::to_string(arguments).unwrap_or_default(),
                    ));
                    events.push(StreamEvent::tool_call_end(id.clone()));
                }
                _ => {}
            }
        }

        events.push(StreamEvent::done(response.usage));
        Ok(Box::pin(stream::iter(events)))
    }

    fn provider_name(&self) -> &str {
        "ollama"
    }
}

#[cfg(test)]
mod tests {
    use rig::OneOrMany;
    use rig::completion::{CompletionResponse, Usage};

    use super::*;

    /// An answer as rig hands it over: each call's ID is the tool's name, because Ollama sends none.
    fn answer_with_bash_calls(commands: &[&str]) -> LlmResponse {
        let calls = commands.iter().map(|command| {
            AssistantContent::tool_call("bash", "bash", serde_json::json!({ "command": command }))
        });
        convert_response(CompletionResponse {
            choice: OneOrMany::many(calls).unwrap(),
            usage: Usage::new(),
            raw_response: (),
            message_id: None,
        })
    }

    fn call_ids(response: &LlmResponse) -> Vec<String> {
        response
            .tool_calls()
            .into_iter()
            .map(|part| match part {
                ContentPart::ToolCall { id, .. } => id.clone(),
                _ => unreachable!(),
            })
            .collect()
    }

    #[test]
    fn every_tool_call_gets_its_own_id() {
        let mut ids = call_ids(&answer_with_bash_calls(&["one", "two"]));
        ids.extend(call_ids(&answer_with_bash_calls(&["three"])));
        assert_eq!(ids.len(), 3);
        let distinct: std::collections::HashSet<&String> = ids.iter().collect();
        assert_eq!(distinct.len(), 3, "IDs are shared: {ids:?}");
    }
}
