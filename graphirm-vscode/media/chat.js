import { getCurrentSessionId } from './main.js';

let _send;
let _thinking = false;
let hitlPaused = false;
let _pauseSending = false;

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
  if (msg.type === 'session_loaded') {
    renderMessages(msg.messages || []);
  } else if (msg.type === 'refreshed') {
    renderMessages(msg.messages || [], waitingCards());
  } else if (msg.type === 'thinking_start') {
    setThinking(true);
  } else if (msg.type === 'thinking_end') {
    setThinking(false);
    waitingCards().forEach((card) => card.remove()); // nothing waits once the agent has ended
  }
}

function setThinking(on) {
  _thinking = on;
  document.getElementById('thinking-bar').hidden = !on;
  document.getElementById('abort-btn').hidden = !on;
  document.getElementById('send-btn').hidden = on;
}

function renderMessages(messages, keep = []) {
  const container = document.getElementById('messages');
  container.innerHTML = '';
  messages.forEach(m => appendMessage(m, false));
  container.append(...keep);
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

/** A reply is not trusted: a script in it could press the approval buttons. Same rules as the web app. */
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
  // Reset for the incoming session — avoid stale state on session switch.
  hitlPaused = false;
  _pauseSending = false;
  document.getElementById('hitl-pause-btn')?.remove();
  const btn = document.createElement('button');
  btn.id = 'hitl-pause-btn';
  btn.className = 'hitl-pause-btn';
  btn.textContent = '⏸ Pause';
  btn.onclick = () => toggleHitlPause(sessionId);
  const controls = document.querySelector('.session-controls');
  if (controls) controls.appendChild(btn);
}

export function syncPauseButtonState(isPaused) {
  const btn = document.getElementById('hitl-pause-btn');
  if (!btn) return;
  hitlPaused = isPaused;
  btn.title = '';
  btn.textContent = isPaused ? '▶ Resume' : '⏸ Pause';
  btn.classList.toggle('hitl-paused', isPaused);
}

function toggleHitlPause(sessionId) {
  if (_pauseSending) return;
  _pauseSending = true;
  sendDecision({ session_id: sessionId, action: hitlPaused ? 'resume' : 'pause' });
}

// ---------------------------------------------------------------------------
// HITL Approval Card
// ---------------------------------------------------------------------------

export function renderApprovalCard({ node_id, tool_name, arguments: args, is_pause, session_id }) {
  const card = document.createElement('div');
  card.className = 'hitl-approval-card';
  card.dataset.nodeId = node_id;
  if (is_pause) card.dataset.pause = '';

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
    <div class="hitl-status" role="status"></div>
  `;

  const container = document.getElementById('messages');
  container.appendChild(card);
  card.scrollIntoView({ behavior: 'smooth' });
}

/** The page may not call the server, so the extension does. Its answer comes back to `handleDecisionResult`. */
function sendDecision(decision) {
  _send({ type: 'hitl_decision', decision });
}

const DONE = {
  approve: () => '✓ Approved',
  reject: (decision) => `✕ Rejected: ${decision.reason}`,
  modify: () => '✎ Modified and approved',
  resume: () => '▶ Resumed',
};

/** What the server said to a decision. Only now may the page say that it happened. */
export function handleDecisionResult({ decision, error }) {
  const { action, session_id, node_id } = decision;
  const ofSession = action === 'pause' || action === 'resume';
  if (ofSession && session_id === getCurrentSessionId()) {
    _pauseSending = false;
    if (!error) {
      syncPauseButtonState(action === 'pause');
    } else {
      const btn = document.getElementById('hitl-pause-btn');
      if (btn) {
        btn.textContent = action === 'pause' ? '⏸ Pause (failed, try again)' : '▶ Resume (failed, try again)';
        btn.title = error;
      }
    }
  }
  // Pausing has no card. Resuming answers the pause card, whichever button was used.
  const card = waitingCards().find((c) =>
    ofSession ? action === 'resume' && 'pause' in c.dataset : c.dataset.nodeId === node_id
  );
  if (!card) return;
  if (error) {
    setCardStatus(card, `Failed: ${error}`, false);
  } else {
    card.innerHTML = `<div class="hitl-resolved">${escapeHtml(DONE[action](decision))}</div>`;
    card.classList.add('hitl-resolved-card');
  }
}

/** Also true for an answered card, so that a late report does not ask again. */
export function hasApprovalCard(nodeId) {
  return [...document.querySelectorAll('.hitl-approval-card')].some((c) => c.dataset.nodeId === nodeId);
}

function waitingCards() {
  return [...document.querySelectorAll('.hitl-approval-card:not(.hitl-resolved-card)')];
}

function setCardStatus(card, text, sending) {
  card.querySelector('.hitl-status').textContent = text;
  card.querySelectorAll('button').forEach((button) => (button.disabled = sending));
}

function decide(decision) {
  const card = waitingCards().find((c) => c.dataset.nodeId === decision.node_id);
  if (card) setCardStatus(card, 'Sending…', true);
  sendDecision(decision);
}

// Exposed on window so inline onclick handlers work inside the ES module.
window.hitlApprove = function hitlApprove(sessionId, nodeId) {
  decide({ session_id: sessionId, node_id: nodeId, action: 'approve' });
};

window.hitlShowReject = function hitlShowReject(nodeId) {
  document.getElementById(`hitl-reject-${nodeId}`).style.display = 'block';
};

window.hitlReject = function hitlReject(sessionId, nodeId) {
  const reason = document.getElementById(`hitl-reason-${nodeId}`).value;
  decide({ session_id: sessionId, node_id: nodeId, action: 'reject', reason });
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
    const card = waitingCards().find((c) => c.dataset.nodeId === nodeId);
    setCardStatus(card, 'The changed arguments are not valid JSON. Nothing was sent.', false);
    return;
  }
  decide({ session_id: sessionId, node_id: nodeId, action: 'modify', modified_args: args });
};

window.hitlResume = function hitlResume(sessionId, nodeId) {
  decide({ session_id: sessionId, node_id: nodeId, action: 'resume' });
};
