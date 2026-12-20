# graphirm-agent

The brain. Core agent loop, context engine, multi-agent coordination, knowledge extraction, HITL gate,
and session management. Everything in graphirm that involves deciding what to do next lives here.

---

## Key Components

| File | What |
|------|------|
| `workflow.rs` | `run_agent_loop` — async state machine: receive prompt → build context → call LLM → execute tools → loop until done |
| `context.rs` | `build_context`, `score_node` — relevance scoring (recency + edge weight + BFS distance + PageRank), greedy token budget fill. Tokens are counted with `tiktoken-rs` `o200k_base` (`estimate_tokens_str`); `window_text` / `cap_window_text` cap tool output and Content bodies at 20 kB (first and last 10 kB) for the window, compaction and extraction |
| `compact.rs` | `compact_context` — summarizes old turns when context exceeds budget |
| `session.rs` | `Session`, `SessionMetadata` — persistence, resume by session ID |
| `coordinator.rs` | `Coordinator` — orchestrates subagent spawning, result collection |
| `delegate.rs` | `SubagentTool` — the `delegate` tool; spawns a subagent as a tool call |
| `multi.rs` | `spawn_subagent`, `collect_subagent_results`, `wait_for_subagents` |
| `workspace.rs` | `sanitize_workspace_name` — shared with server for session/subagent directory names |
| `escalation.rs` | Soft escalation — detects repeated identical tool calls, prompts synthesis |
| `hitl.rs` | `HitlGate`, `HitlDecision` — blocks on destructive tools for human approval |
| `event_sink.rs` | `EventBusSink` — `ToolEventSink` adapter; coalesced `GraphUpdate` for long-running tools |
| `pi_delegate/` | `delegate_pi` — spawn Pi (`--mode json`), parse JSONL, write Task/Pi-Agent/tool nodes, observe-only judge |
| `config.rs` | `AgentConfig`, `AgentMode`, `Permission` — loaded from `config/default.toml`; `segment_filter`, `disable_bash` (public servers), `apply_disable_bash_system_notice()` |
| `event.rs` | `AgentEvent`, `EventBus` — SSE streaming from agent loop to server/TUI |
| `error.rs` | `AgentError` enum |
| `knowledge/extraction.rs` | Entity extraction — LLM, GLiNER2 ONNX, or hybrid; `ExtractionBackend` enum |
| `knowledge/reply_pieces.rs` | `record_reply_pieces` — `[agent.reply_pieces]`: cut every reply (HTML index via `pi_delegate::pieces::cut_html_index`, else the markdown parser) into `reply_part` / `reply_line` nodes, stamp `pieces_source`; a line whose `data-src` is `part:<id>` or `reply:<id>#<N>` gets a `DerivedFrom` edge to the cited part (`citation: true`), unknown targets are marked `citation_unresolved` and counted on the reply; Pi replies use `record_reply_pieces_with` and `PiSources`, so `file:<path>` cites Pi's newest read/edit/write call of that file and `tool:<name>` its newest call of that tool; a failed HTML cut stamps `html_cut_error` |
| `knowledge/segments.rs` | Structured response segmentation — parse JSON segments or GLiNER2 fallback (`try_gliner2_fallback`), persist as child `Content` nodes via `Contains` edges |
| `knowledge/memory.rs` | Cross-session memory — HNSW vector search, inject past knowledge into context |
| `knowledge/local_extraction.rs` | `OnnxExtractor` — GLiNER2 ONNX tokenisation + inference (feature-gated); `get_or_init_onnx_extractor` caches sessions process-wide by `model_dir` |
| `impact.rs` | `GraphImpactProvider` — pre-edit structural impact (rg dependents + Knowledge notes + risk scoring) |

**Context scoring weights:** recency 0.3 · edge weight 0.2 · BFS distance 0.3 · PageRank 0.2

---

## Integration Points

**Used by:** `graphirm-server` (HTTP sessions), `graphirm-tui` (chat panel), `src/main.rs` (CLI)

**Depends on:** `graphirm-graph`, `graphirm-llm`, `graphirm-tools`

**Feature `local-extraction`:** Enables GLiNER2 ONNX knowledge extraction; needs `GLINER2_MODEL_DIR`.

---

## How to Test

```bash
# Standard tests
cargo test -p graphirm-agent

# With GLiNER2 local extraction
GLINER2_MODEL_DIR=/path/to/gliner2 cargo test -p graphirm-agent --features local-extraction

# Key test files
tests/test_session_metadata.rs         # session persist/resume
tests/multi_agent_integration.rs       # coordinator + subagent spawning
tests/test_escalation_integration.rs
tests/knowledge_integration.rs
tests/test_segments_integration.rs     # segment parse → persist → graph round-trip
```
