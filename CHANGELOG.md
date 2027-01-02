# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- **Anyone who could reach `graphirm serve` could run commands on it.** Every build before `a3fd56d` is affected:
  - Builds before `26f53cc` (2026-04-05) had no key check at all.
  - From `6ae45b8` (the same day) the server gave its key away: `GET /api/client-config` returned it without asking for
    one, and by default any website open in a browser on the same machine could read the answer.

  Anyone with the key could start a session, and approve its tool calls or turn on auto-approve, which was on by
  default from `3d47f60` (2026-09-28) until the change below. **If you run `graphirm serve`: upgrade first, then replace `GRAPHIRM_API_KEY` and
  every other key that server could read**, such as model provider keys. Do this even if the server only listened on
  `127.0.0.1`. Fixed by these changes:
  - `/api/client-config` is gone. The web app asks for the key once in each browser and keeps it until you sign out.
  - `VITE_API_KEY` is no longer used, in the build or in the `Dockerfile`. A web app built with it has the key in its
    public files: rebuild it, and replace the key.
  - Other websites cannot read the server's answers unless `GRAPHIRM_ALLOWED_ORIGINS` lists them. An entry that is not
    an origin, and `*`, stop the server at start.
  - The server refuses to start with an empty `GRAPHIRM_API_KEY`, which used to turn the key check off.
  - Replies and tool results are cleaned before the web app and the VS Code panel show them, so a script hidden in one
    cannot run. The web app also sends a Content-Security-Policy. Images from other websites no longer load in replies.

### Added

- `graphirm knowledge about <name>...` shows the pinned notes about exact names, such as file paths, newest first.
- `graphirm knowledge list` shows the oldest notes up to its limit (50 by default) and now says on stderr how many newer ones it
  left out. With `--json`, an empty list is now `[]`.

### Changed

- **Sessions created over HTTP now ask before a destructive tool runs.** `default_auto_approve` is now `false`, in the
  shipped config and when the setting is missing. `bash`, `write`, `edit` and `delegate_pi` wait until someone approves
  the call. Sessions restored after a restart ask too. **A script that prompts sessions now waits forever unless it
  answers the calls or creates its sessions with `"auto_approve": true`.** To turn asking off for all new sessions, set
  `default_auto_approve = true` under `[agent]`.
- **Default LLM provider switched to DeepSeek** — all hardcoded `anthropic/claude-sonnet-4-20250514` defaults replaced with `deepseek/deepseek-chat`. Affected: `config/default.toml`, `AgentConfig::default()`, CLI `--model` flag default, and server `GRAPHIRM_MODEL` fallback. Set `DEEPSEEK_API_KEY` in your environment (or `.env`) to use the defaults out of the box. Anthropic remains a fully supported provider; pass `--model anthropic/<model>` or set `GRAPHIRM_MODEL=anthropic/<model>` to use it.

### Fixed

- **A Pi run no longer starts the whole task again when the reply is not in page format.** The second start cost extra, worked on
  files the first had changed, and got the full time limit again. Such a reply is cut into pieces as markdown.
- **`graphirm pi-run` now says what a run cost.** Its output has `turns`, `cost_usd` and `cost_complete`, summed over all tries,
  and the Pi agent node holds the totals of its own try. Turns without text count too. `cost_complete` is false when Pi reported
  tokens without a price, or the run was stopped or failed.
- **"Approve Modified" in the web app ran the original arguments, not the edited ones.** The app sent the edited arguments
  with `approve`, which ignores them. It now sends `modify`. **API change:** `approve` with `modified_args` is refused
  with 400. Use `modify` to run changed arguments.
- **A waiting approval was lost when the page was reloaded or the connection dropped.** Sessions now report it as
  `pending_approval`, and the web app shows the card again. An approval that follows another one closely no longer
  disappears, and an answer sent right after the event no longer fails.
- **The VS Code panel showed the first session as selected without opening it.** Picking it did nothing, so with one session,
  an approval that it waited for could not be answered. The list now starts at "choose a session".
- **With an Ollama model, all calls to one tool shared one ID.** A result could be put with the wrong call, and a late second
  click on an approval could approve the next command. Each call now has its own ID. Calls stored before this change keep
  the old one.
- **A session forgot its earlier conversation after a server restart.** The model was sent only the messages after the restart.
  A restored session now goes on after its newest message, and its turn numbers go on too. Sessions that were already
  used after a restart keep that break: the messages before it stay in the graph, but are not sent.
- **A session's token count started at 0 again after a server restart,** and `max_session_tokens` with it. The tokens used before the
  restart now count. **A session that has reached its limit stays stopped after a restart:** raise `max_session_tokens` to go on with it.
- **Workflow and multi-agent tests hang indefinitely** — root cause was a connection pool deadlock in `GraphStore::list_recent_nodes`. The method held the single r2d2 pool connection while calling `get_node()` in a loop, which tried to acquire a second connection from the same pool — deadlocking the calling thread. Fixed by rewriting the method as a single SQL query that fetches all five columns at once (matching the pattern already used in `get_agent_nodes`). This unblocked all 136 agent unit tests and all 59 server unit tests; `cargo test --lib` across the workspace now completes in under 0.3 s per crate.

- **VS Code/Cursor extension panel fails on new session** — two root causes corrected:
  - **Port mismatch:** Server `--port` default was `3000` but extension expected `5555`; all API calls hit connection refused. Server default changed to `5555` to align with the extension's `graphirm.serverUrl` default.
  - **Field name mismatch:** `ApiClient.createSession` was sending `{ name }` but the server reads `body.agent`, so the user-provided session name was silently discarded. Fixed to send `{ agent: name }`. Additionally, the `Session` TypeScript interface declared `name` (undefined at runtime) instead of `agent`; fixed across `ApiClient.ts`, `GraphirmPanel.ts`, and `sessions.js`. Status type also expanded to match all server variants (`completed`, `failed`, `cancelled`).
- **Broken test compilation** — `cargo test --workspace` now compiles and passes cleanly across all crates
  - Added `SessionStatus` and `SessionMetadata` types to `graphirm-agent` crate (were planned but never implemented)
  - Added `get_agent_nodes()` query to `GraphStore` for session restoration on startup
  - Made `session` and `request_log` modules public in `graphirm-server`
  - Declared and wired `middleware` module — `request_logging` middleware now active in `create_router`
  - Added `tempfile` dev-dependency to server crate for request log tests

---

## [3.0.0] - 2026-03-07

### Added

- **Agent Trace Export CLI** — Export sessions to the open-standard Agent Trace interchange format (CC BY 4.0)
  - `graphirm export <session-id>` — export to stdout
  - `graphirm export <session-id> --output trace.json` — export to file
  - Supports linking AI conversations to code changes, documentation systems, and custom tools
  - Complete tool call nesting and metadata preservation
- **Soft Escalation in Agent Loop** — Graceful intervention when repeated tool calls detected
  - Detects repeated tool calls within configurable sliding window
  - Injects synthesis directive as system message instead of hard recursion limit
  - Allows model final attempt to synthesize findings before enforcement
  - Configurable via `soft_escalation_turn` and `soft_escalation_threshold`
  - Emits `SoftEscalationTriggered` events for observability
  - New metrics endpoint: `GET /api/sessions/{id}/escalations`
  - Fixed synthesis context bug for proper LLM message formatting
  - Database pool expanded from 4 to 20 connections for concurrent sessions
- **DAG Timeline Layout** — Visual redesign of graph explorer with temporal and type-based node positioning
- **Session Restoration** — Sessions automatically survive server restarts with full history preserved
- **Landing Page** — graphirm.ai static site with installation and usage documentation
- **Phase 9: Knowledge Layer** ✅ INTEGRATED
  - GLiNER2 ONNX entity extraction for knowledge graphs
  - HNSW vector search for cross-session memory retrieval
  - Hybrid extraction backend (local + cloud options)
  - Cross-session context injection for improved relevance
  - 12 completed tasks with full test coverage
  - Merged into main on 2026-03-07

### Platform Features

- Graph-native session persistence with SQLite
- Multi-provider LLM support (Anthropic, DeepSeek, OpenAI, Ollama, 17+ via rig-core)
- VS Code / Cursor extension with two-pane chat + live graph visualization
- Single-binary deployment (no Docker, no runtime dependencies)
- REST API with SSE streaming
- Cross-session memory with knowledge layer

---

## [2.0.0] - Previous

### Added

- HTTP server with REST API and SSE events
- Knowledge layer with cross-session memory
- Web UI with graph visualization

---

## [1.0.0] - Previous

### Added

- Multi-agent framework
- Graph-based context engine
- TUI with ratatui

---

## [MVP] - Previous

### Added

- Single-agent implementation
- Graph-native data model (rusqlite + petgraph)
- LLM provider abstraction (rig-core)
- Tool execution system with tokio
- TUI interface
