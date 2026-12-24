import { getCurrentSessionId } from './main.js';

/** Absolute API URL (webview origin is vscode-webview://). */
function graphirmApiUrl(path) {
  const base =
    typeof window !== 'undefined' && window.__GRAPHIRM_SERVER__
      ? String(window.__GRAPHIRM_SERVER__).replace(/\/$/, '')
      : '';
  return base ? `${base}${path}` : path;
}

function graphirmAuthHeaders(extra = {}) {
  const h = { ...extra };
  const k = typeof window !== 'undefined' && window.__GRAPHIRM_API_KEY__;
  if (k) h.Authorization = `Bearer ${k}`;
  return h;
}

let _send;
let _thinking = false;
let hitlPaused = false;

export function initChat(send) {
  _send = send;

  const sendBtn = document.getElementById('send-btn');
  const abortBtn = document.getElementById('abort-btn');
  const input = document.getElementById('prompt-input');

  sendBtn.addEventListener('click', sendPrompt);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });

  abortBtn.addEventListener('click', () => {
    const id = getCurrentSessionId();
    if (id) _send({ type: 'abort', session_id: id });
  });
}

function sendPrompt() {
  const id = getCurrentSessionId();
  const input = document.getElementById('prompt-input');
  const content = input.value.trim();
  if (!content || _thinking) return;

  if (!id) {
    // No session yet — request one, then the extension host will reply with
    // session_created; we re-queue the prompt via a one-shot listener.
    _pendingPrompt = content;
    input.value = '';
    _send({ type: 'request_session_name' });
    return;
  }

  _send({ type: 'send_prompt', session_id: id, content });
  input.value = '';
  appendMessage({ role: 'user', content, id: `optimistic-${Date.now()}` });
}

// Holds a prompt that was typed before a session existed.
let _pendingPrompt = null;

export function flushPendingPrompt(sessionId) {
  if (!_pendingPrompt) return;
  const content = _pendingPrompt;
  _pendingPrompt = null;
  _send({ type: 'send_prompt', session_id: sessionId, content });
  appendMessage({ role: 'user', content, id: `optimistic-${Date.now()}` });
}

export function handleChatMessage(msg) {
  if (msg.type === 'session_loaded' || msg.type === 'refreshed') {
    renderMessages(msg.messages || []);
  } else if (msg.type === 'thinking_start') {
    setThinking(true);
  } else if (msg.type === 'thinking_end') {
    setThinking(false);
  }
}

function setThinking(on) {
  _thinking = on;
  document.getElementById('thinking-bar').hidden = !on;
  document.getElementById('abort-btn').hidden = !on;
  document.getElementById('send-btn').hidden = on;
}

function renderMessages(messages) {
  const container = document.getElementById('messages');
  container.innerHTML = '';
  messages.forEach(m => appendMessage(m, false));
  container.scrollTop = container.scrollHeight;
}

function appendMessage(msg, scroll = true) {
  const container = document.getElementById('messages');
  const div = document.createElement('div');
  div.className = `message ${msg.role}`;
  div.dataset.nodeId = msg.id;

  const label = document.createElement('div');
  label.className = 'role-label';
  label.textContent = msg.role;
  div.appendChild(label);

  const content = document.createElement('div');
  if (msg.role === 'tool') content.innerHTML = `<code>${escapeHtml(msg.content)}</code>`;
  else content.append(...renderReply(msg.content || ''));
  div.appendChild(content);

  container.appendChild(div);
  if (scroll) container.scrollTop = container.scrollHeight;
}

/** A reply is not trusted: a script in it could read the key this page holds. Same rules as the web app. */
function renderReply(text) {
  const body = DOMPurify.sanitize(marked.parse(text), {
    USE_PROFILES: { html: true },
    FORBID_TAGS: ['style', 'form', 'button', 'select', 'textarea'],
    FORBID_ATTR: ['style'],
    ALLOW_DATA_ATTR: false,
    RETURN_DOM: true,
  });
  for (const input of body.querySelectorAll('input')) {
    if (input.getAttribute('type') === 'checkbox') input.setAttribute('disabled', '');
    else input.remove();
  }
  return body.childNodes;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ---------------------------------------------------------------------------
// HITL Pause / Resume button
// ---------------------------------------------------------------------------

export function renderPauseButton(sessionId) {
  hitlPaused = false; // Reset for the incoming session — avoid stale state on session switch.
  document.getElementById('hitl-pause-btn')?.remove();
  const btn = document.createElement('button');
  btn.id = 'hitl-pause-btn';
  btn.className = 'hitl-pause-btn';
  btn.textContent = '⏸ Pause';
  btn.onclick = () => toggleHitlPause(sessionId, btn);
  const controls = document.querySelector('.session-controls');
  if (controls) controls.appendChild(btn);
}

export function syncPauseButtonState(isPaused) {
  const btn = document.getElementById('hitl-pause-btn');
  if (!btn) return;
  hitlPaused = isPaused;
  btn.textContent = isPaused ? '▶ Resume' : '⏸ Pause';
  btn.classList.toggle('hitl-paused', isPaused);
}

function toggleHitlPause(sessionId, btn) {
  hitlPaused = !hitlPaused;
  const endpoint = hitlPaused ? 'pause' : 'resume';
  fetch(graphirmApiUrl(`/api/sessions/${sessionId}/${endpoint}`), {
    method: 'POST',
    headers: graphirmAuthHeaders(),
  })
    .catch((err) => console.error('[HITL] pause/resume failed:', err));
  btn.textContent = hitlPaused ? '▶ Resume' : '⏸ Pause';
  btn.classList.toggle('hitl-paused', hitlPaused);
}

// ---------------------------------------------------------------------------
// HITL Approval Card
// ---------------------------------------------------------------------------

export function renderApprovalCard({ node_id, tool_name, arguments: args, is_pause, session_id }) {
  const card = document.createElement('div');
  card.className = 'hitl-approval-card';
  card.dataset.nodeId = node_id;

  const argsStr = typeof args === 'string' ? args : JSON.stringify(args, null, 2);
  const title = is_pause
    ? '&#9646;&#9646; Agent paused &mdash; waiting for resume'
    : `&#9888; Agent wants to run: <strong>${escapeHtml(tool_name)}</strong>`;

  // Escape IDs used in onclick attribute strings to prevent attribute injection.
  const eSid = escapeHtml(session_id);
  const eNid = escapeHtml(node_id);

  card.innerHTML = `
    <div class="hitl-header">${title}</div>
    ${!is_pause ? `
    <details class="hitl-args">
      <summary>Arguments</summary>
      <pre>${escapeHtml(argsStr)}</pre>
    </details>
    ` : ''}
    <div class="hitl-actions" id="hitl-actions-${eNid}">
      ${is_pause ? `
      <button class="hitl-btn hitl-resume" onclick="hitlResume('${eSid}', '${eNid}')">&#9654; Resume</button>
      ` : `
      <button class="hitl-btn hitl-approve" onclick="hitlApprove('${eSid}', '${eNid}')">&#10003; Approve</button>
      <button class="hitl-btn hitl-modify" onclick="hitlModify('${eSid}', '${eNid}')">&#9998; Modify</button>
      <button class="hitl-btn hitl-reject" onclick="hitlShowReject('${eNid}')">&#10005; Reject</button>
      `}
    </div>
    <div class="hitl-reject-form" id="hitl-reject-${eNid}" style="display:none">
      <textarea class="hitl-reason" id="hitl-reason-${eNid}" placeholder="Reason for rejection..."></textarea>
      <button class="hitl-btn hitl-reject-confirm" onclick="hitlReject('${eSid}', '${eNid}')">Send rejection</button>
    </div>
    <div class="hitl-modify-form" id="hitl-modify-${eNid}" style="display:none">
      <textarea class="hitl-args-edit" id="hitl-args-edit-${eNid}">${escapeHtml(argsStr)}</textarea>
      <button class="hitl-btn hitl-modify-confirm" onclick="hitlModifyConfirm('${eSid}', '${eNid}')">Run modified</button>
    </div>
  `;

  const container = document.getElementById('messages');
  container.appendChild(card);
  card.scrollIntoView({ behavior: 'smooth' });
}

function postHitlAction(sessionId, nodeId, body) {
  fetch(graphirmApiUrl(`/api/graph/${sessionId}/node/${nodeId}/action`), {
    method: 'POST',
    headers: graphirmAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  }).catch((err) => console.error('[HITL] action request failed:', err));
}

function resolveHitlCard(nodeId, summary) {
  const card = document.querySelector(`.hitl-approval-card[data-node-id="${nodeId}"]`);
  if (card) {
    card.innerHTML = `<div class="hitl-resolved">${escapeHtml(summary)}</div>`;
    card.classList.add('hitl-resolved-card');
  }
}

// Exposed on window so inline onclick handlers work inside the ES module.
window.hitlApprove = function hitlApprove(sessionId, nodeId) {
  postHitlAction(sessionId, nodeId, { action: 'approve' });
  resolveHitlCard(nodeId, '✓ Approved');
};

window.hitlShowReject = function hitlShowReject(nodeId) {
  document.getElementById(`hitl-reject-${nodeId}`).style.display = 'block';
};

window.hitlReject = function hitlReject(sessionId, nodeId) {
  const reason = document.getElementById(`hitl-reason-${nodeId}`).value;
  postHitlAction(sessionId, nodeId, { action: 'reject', reason });
  resolveHitlCard(nodeId, `✕ Rejected: ${reason}`);
};

window.hitlModify = function hitlModify(sessionId, nodeId) {
  document.getElementById(`hitl-modify-${nodeId}`).style.display = 'block';
};

window.hitlModifyConfirm = function hitlModifyConfirm(sessionId, nodeId) {
  const raw = document.getElementById(`hitl-args-edit-${nodeId}`).value;
  let args;
  try {
    args = JSON.parse(raw);
  } catch (_e) {
    alert('Invalid JSON in modified arguments');
    return;
  }
  postHitlAction(sessionId, nodeId, { action: 'modify', modified_args: args });
  resolveHitlCard(nodeId, '✎ Modified and approved');
};

window.hitlResume = function hitlResume(sessionId, nodeId) {
  fetch(graphirmApiUrl(`/api/sessions/${sessionId}/resume`), {
    method: 'POST',
    headers: graphirmAuthHeaders(),
  })
    .catch((err) => console.error('[HITL] resume request failed:', err));
  resolveHitlCard(nodeId, '▶ Resumed');
  syncPauseButtonState(false);
};
