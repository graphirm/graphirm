# graphirm

Graphirm is a tool that records agent work in a typed graph. It runs a coding agent, and stores every message, tool call, file change and approval as a typed node or edge you can query later.

It is one Rust binary with an embedded SQLite store. The agent also calls programs that must be installed: `bash`, `git`, `rg` (ripgrep) for search, and `cargo` for `cargo_check`. The browser UI is read from `web-app/dist/` or `web/` on disk.

---

## Why a graph?

Many coding agents keep a conversation as a list of messages. Graphirm keeps it as a graph, which allows:

- **Relevance-scored context** — PageRank + recency decay + edge type weights + BFS distance, not "last N messages"
- **Cross-session memory** — available when `EMBEDDING_BACKEND` is set. Knowledge nodes are then embedded, and high-PageRank matches can surface in a later session. It is off by default.
- **Entity extraction** — GLiNER2 ONNX or LLM-based extraction of entities and relationships for semantic search
- **Delegation to Pi** — `serve` can hand a task to the Pi coding agent and record its run in the same graph. It is off by default (`[agent.pi]`).
- **Session replay** — the graph _is_ the audit trail
- **Soft escalation** — detects repeated tool calls and gracefully prompts synthesis before hard limits

---

## Quick start

### Terminal UI

```bash
# Build
cargo build --release

# Set your API key (OpenRouter is the default provider)
export OPENROUTER_API_KEY=sk-or-...

# Start a chat session
./target/release/graphirm chat
```

**Which model runs:** the shipped `config/default.toml` sends every turn to `google/gemini-3.8-flash` through OpenRouter, whatever model you choose. To use your own choice, delete the sections of that file whose names start with `agent.routing` or `agent.adaptive_routing`. Then set the key for your provider and pass `--model`:

```bash
./target/release/graphirm chat --model deepseek/deepseek-chat   # needs DEEPSEEK_API_KEY
./target/release/graphirm chat --model anthropic/claude-opus-4-5   # needs ANTHROPIC_API_KEY
./target/release/graphirm chat --model openai/gpt-4o   # needs OPENAI_API_KEY
./target/release/graphirm chat --model ollama/qwen2.5:72b   # local, no key
```

The terminal UI has no approval gate: `bash`, `write` and `edit` run without asking. Use the browser UI or the extension to approve each call.

The graph database is stored in your data folder by default, which is `~/.local/share/graphirm/graph.db` on Linux. Override with `--db /path/to/graph.db`.

### Browser UI

```bash
# Build the web UI once (or after changes)
cd web-app && npm install && npm run build && cd ..

# Set your model key, and choose a key that clients will sign in with
export OPENROUTER_API_KEY=sk-or-...
export GRAPHIRM_API_KEY="$(openssl rand -hex 32)"
echo "$GRAPHIRM_API_KEY"

# Work in the current folder. Without this, sessions use /data/workspaces, the Docker path
export GRAPHIRM_DISABLE_WORKSPACES=1

# Start the server, which also serves the web UI
./target/release/graphirm serve

# Open http://localhost:5555 and enter the GRAPHIRM_API_KEY printed above
```

`serve` listens on `127.0.0.1:5555` unless you pass `--host` and `--port`. It takes its model from `GRAPHIRM_MODEL`, once the routing sections described above are deleted.

Features: interactive graph whiteboard (pan/zoom/drag), node expansion with markdown + syntax highlighting, four layout modes (DAG, timeline, masonry, free), canvas annotations, steer-from-node, HITL approval cards, per-session auto-approve.

#### HTTP server security

`graphirm serve` expects a shared API key on every `/api/*` route except `/api/health`:

- Set **`GRAPHIRM_API_KEY`** in the environment before starting the server. It does not start without a key, or with an empty one.
- REST clients send **`Authorization: Bearer <key>`**. Browser **`EventSource`** cannot set headers; use **`?token=<key>`** on the SSE URL (supported for streams).
- **`GRAPHIRM_ALLOWED_ORIGINS`** — optional comma-separated list of other websites that may use the API from a browser, for example `https://app.example.com,http://localhost:5173`. If unset, only the server's own pages can. Paths and `*` are refused when the server starts.

**Disabling shell on shared hosts:** in `config/default.toml`, under **`[agent]`**, set **`disable_bash = true`**. The agent will not receive the `bash` tool in its API schema, and any direct `bash` call fails with a clear error; a short system-prompt notice explains the restriction.

**Per-session LLM token cap:** set **`max_session_tokens`** (e.g. `500000`) under **`[agent]`** to limit cumulative completion usage (each turn adds `input_tokens + output_tokens` from the provider). When the cap is exceeded, the in-flight assistant message is still saved, streaming ends with **`message_end`**, and the session status becomes **`token_cap_exceeded`**. `GET /api/sessions/:id` includes **`tokens_used`** and **`max_session_tokens`**. Omit the field or set it only in deploy config for unlimited usage (default).

**Web app:** it asks for the key once in each browser and keeps it there until you choose **Sign out**. The server never sends the key to a page, and the key is not part of the build. Images from other websites do not load in replies.

**VS Code / Cursor extension:** **Graphirm → `graphirm.apiKey`** in settings.

### VS Code / Cursor extension

```bash
# Start the server as shown under "Browser UI", then package the extension
cd graphirm-vscode && npm install && npm run package
# Then: Extensions: Install from VSIX... in Cursor/VS Code, and choose the .vsix file
```

Put your `GRAPHIRM_API_KEY` in the `graphirm.apiKey` setting.

Open the panel: `Ctrl+Shift+P` → **Graphirm: Open Panel**

---

## Supported providers

Use `--model <provider>/<model>` with `chat`, and `GRAPHIRM_MODEL=<provider>/<model>` with `serve`. The shipped config overrides both: see [Terminal UI](#terminal-ui).

| Provider | Env var | Example model |
|----------|---------|---------------|
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek/deepseek-chat` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic/claude-opus-4-5` |
| OpenAI | `OPENAI_API_KEY` | `openai/gpt-4o` |
| OpenRouter (default) | `OPENROUTER_API_KEY` | `openrouter/qwen/qwen3-coder:free` |
| Ollama (local) | — | `ollama/qwen2.5:72b` |

---

## Architecture

```
graphirm/
├── crates/
│   ├── graph/          # GraphStore — SQLite + petgraph, node/edge CRUD, PageRank, BFS, HNSW
│   ├── llm/            # LLM provider trait — Anthropic, OpenAI, DeepSeek, Ollama, OpenRouter
│   ├── tools/          # Built-in tools — bash, read, write, edit, grep, find, ls, fetch_url, graph_query
│   ├── agent/          # Agent loop, context engine, multi-agent, knowledge extraction, HITL
│   ├── tui/            # Terminal UI — ratatui chat panel + graph explorer
│   └── server/         # HTTP API — axum REST + SSE streaming
├── graphirm-vscode/    # VS Code / Cursor extension — chat + live graph visualization
├── web-app/            # React + React Flow interactive whiteboard UI
├── web/                # Vanilla JS fallback UI (no build step)
└── src/
    └── main.rs         # CLI entrypoint — chat, graph, serve subcommands
```

### Graph data model

**Five node types:** `Interaction` (messages), `Agent` (instances), `Content` (files, command output), `Task` (DAG work items), `Knowledge` (extracted entities)

**Fifteen edge types:** `RespondsTo`, `SpawnedBy`, `DelegatesTo`, `DependsOn`, `Produces`, `Reads`, `Modifies`, `Summarizes`, `Contains`, `FollowsUp`, `Steers`, `RelatesTo`, `DerivedFrom`, `ApprovedBy`, `RejectedBy`

### Context engine

Each context window is built by scoring every candidate node on four signals:

| Signal | Weight | Formula |
|--------|--------|---------|
| Recency | 0.3 | `e^(-decay × hours_since_creation)` |
| Edge weights | 0.2 | Σ `weight(edge_type)` per edge touching node |
| Graph distance | 0.3 | `1 / (1 + BFS_hops_from_current_turn)` |
| PageRank | 0.2 | Node importance across the full graph |

A greedy knapsack fills the token budget with the highest-scored nodes. Knowledge nodes compete on the same score as conversation turns — agent identity emerges from the graph, not from a hardcoded system prompt.

---

## Configuration

Graphirm reads `config/default.toml` from the folder you start it in, or the file named in `GRAPHIRM_CONFIG`. For example:

```toml
[agent]
soft_escalation_turn = 8
soft_escalation_threshold = 2
default_auto_approve = false
```

Only `[agent]`, its sub-tables and `[permissions]` are read. The host and port come from `--host` and `--port`, and the database path from `--db`.

The shipped file turns on model routing (`[agent.routing]` and `[agent.adaptive_routing]`), which chooses the model for each turn.

---

## Security model

- **Tool permissions** — Per-agent config can allow or deny tools by name. Tools not listed default to allowed. Use `Deny` for tools you do not want an agent to call.
- **Destructive tools** — `bash`, `write`, `edit`, `delegate_pi` and any script plugin marked destructive can change files or run commands. Only these are subject to human-in-the-loop (HITL) gating.
- **HITL gate** — The agent loop blocks before executing any destructive tool call and waits for a decision: `Approve`, `Reject(reason)`, or `Modify(new_args)`. Sessions made through the API ask by default. Auto-approve runs these calls without asking: switch it on for one session in the web app or the API, or for all new sessions with `default_auto_approve = true` under `[agent]`. The terminal UI has no approval gate.
- **Sandboxing** — There is no process or filesystem sandbox. Run Graphirm in a restricted environment (container, dedicated user) if you need isolation.

---

## Pi run recordings

When `delegate_pi` runs, Graphirm copies Pi's raw `--mode json` stdout to `~/.graphirm/pi-runs/*.jsonl`. Override the directory with `GRAPHIRM_PI_RUNS_DIR`, or set it to `off` to disable recording.

Those files are not the graph. The graph stores assistant text with thinking and tool-call parts removed. A recording keeps the whole stream: thinking, tool names and arguments, and file contents the run read. Treat the directory as private.

The directory is capped at 256 MiB. Older `*.jsonl` files are deleted to make room. A single run stops being copied once its file reaches 32 MiB; the bytes already written stay. Nothing else in that directory is deleted.

---

## Knowledge extraction

After a turn, `serve` can extract entities with one of two backends:

| Backend | Cost | Offline | When it is used |
|---------|------|---------|-----------------|
| **LLM** (default) | API cost per turn | No | unless the local backend is available |
| **Local** (GLiNER2 ONNX) | None | Yes | when built with `--features local-extraction` and a model is found |

`GLINER2_MODEL_DIR` names the model folder; see the [setup guide](docs/guides/gliner2-setup.md). Set `GRAPHIRM_EXTRACTION=0` to turn extraction off.

---

## Per-session workspaces

Set `workspaces_root` in `config/default.toml` to give each session its own working directory. The shipped file uses `/data/workspaces`, which suits the Docker image. Elsewhere, change it to a folder you can write to, or set `GRAPHIRM_DISABLE_WORKSPACES=1`:

```toml
[agent]
workspaces_root = "/workspaces"
```

Sessions get `<root>/<workspace>/` as their working directory. The workspace name is stored in the graph and restored on server restart. Pass `"workspace": "my-project"` when creating a session via the API, or let it default to the sanitized session name.

---

## Tech stack

| Component | Library |
|-----------|---------|
| Language | Rust (stable, MSRV 1.88) |
| Graph DB | rusqlite + petgraph (custom layer) |
| Vector index | instant-distance (HNSW) |
| LLM | rig-core 0.33 (Anthropic, OpenAI, DeepSeek, Ollama, OpenRouter) |
| TUI | ratatui |
| HTTP | axum + SSE |
| Async | tokio |
| Web UI | React 19 + React Flow v12 + dagre |

---

## License

MIT. See [LICENSE](LICENSE).
