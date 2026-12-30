// The approval buttons, from a click in the panel to the request the server receives.
// The page (media/) and the extension code (src/) are the real ones; VS Code and the server are stand-ins.
//
// Run: npm ci here and in ../web-app (which has jsdom), then `node --test 'test/*.test.mjs'` in this folder.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import { after, afterEach, before, beforeEach, test } from 'node:test';
import * as esbuild from 'esbuild';

const root = new URL('..', import.meta.url).pathname;
const { JSDOM } = createRequire(new URL('../../web-app/package.json', import.meta.url))('jsdom');

const bundle = async (entry, options) =>
  (await esbuild.build({ entryPoints: [root + entry], bundle: true, write: false, logLevel: 'error', ...options }))
    .outputFiles[0].text;

let hostCode, pageCode, server, baseUrl;
let received = []; // what the server got
let answer; // what it says next: [status, body]
let sessions; // the sessions that the server lists
let waiting; // the approval that the server reports with the session
let stream; // the open event stream
let closePanel; // ends that stream, or the test never exits

before(async () => {
  hostCode = await bundle('src/GraphirmPanel.ts', { format: 'cjs', platform: 'node', external: ['vscode'] });
  pageCode = await bundle('media/main.js', { format: 'iife' });
  server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (part) => (body += part));
    req.on('end', () => {
      if (req.method === 'POST') {
        received.push({ url: req.url, key: req.headers.authorization, body: body ? JSON.parse(body) : null });
        res.writeHead(answer[0]);
        return res.end(answer[1]);
      }
      if (req.url.startsWith('/api/events/')) {
        stream = res;
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        return res.write(':\n\n');
      }
      const isGraph = req.url.startsWith('/api/graph/');
      res.setHeader('Content-Type', 'application/json');
      if (req.url === '/api/sessions/s1') {
        return res.end(JSON.stringify({ id: 's1', agent: 'a', status: 'running', pending_approval: waiting }));
      }
      if (req.url === '/api/sessions') return res.end(JSON.stringify(sessions));
      return res.end(isGraph ? '{"nodes":[],"edges":[]}' : '[]');
    });
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  baseUrl = `http://127.0.0.1:${server.address().port}`;
});
after(() => {
  server.close();
  server.closeAllConnections();
});

/** Send an event the way crates/server/src/sse.rs does: the payload sits in `data`, inside a wrapper. */
async function serverEvent(event_type, data) {
  const text = `event: ${event_type}\ndata: ${JSON.stringify({ session_id: 's1', event_type, data })}\n\n`;
  const cut = text.indexOf('\n') + 1; // a long event can arrive in pieces
  stream.write(text.slice(0, cut));
  await settle();
  stream.write(text.slice(cut));
  await settle();
}
afterEach(() => closePanel());
beforeEach(() => {
  received = [];
  answer = [204, ''];
  sessions = [];
  waiting = undefined;
});

/** The page may call a server only if its own policy says so. jsdom does not enforce that, so this does. */
function pageFetch(html) {
  const policy = html.match(/Content-Security-Policy"\s+content="([^"]*)"/)[1];
  return policy.includes('connect-src')
    ? fetch
    : () => Promise.reject(new TypeError('Refused to connect: blocked by the Content-Security-Policy'));
}

/** Open the panel with one session just created, or with only the list of sessions, as after a restart. */
async function openPanel({ created = true } = {}) {
  let toHost, window;
  const settings = { serverUrl: baseUrl, apiKey: 'test-key' };
  const panel = {
    webview: {
      cspSource: 'vscode-webview://test',
      asWebviewUri: (uri) => uri,
      postMessage: (data) => window?.dispatchEvent(new window.MessageEvent('message', { data })),
      onDidReceiveMessage: (handler) => (toHost = handler),
    },
    onDidDispose() {},
    reveal() {},
    dispose() {},
  };
  const vscode = {
    Uri: { file: (path) => path },
    ViewColumn: { Beside: 2 },
    window: { createWebviewPanel: () => panel, showErrorMessage: assert.fail },
    workspace: { getConfiguration: () => ({ get: (name, fallback) => settings[name] ?? fallback }) },
  };
  const host = { exports: {} };
  const require = createRequire(import.meta.url);
  new Function('require', 'module', 'exports', hostCode)(
    (name) => (name === 'vscode' ? vscode : require(name)),
    host,
    host.exports,
  );
  host.exports.GraphirmPanel.createOrShow({ extensionPath: root }, { setStatus() {} });

  const html = panel.webview.html;
  const dom = new JSDOM(html, { runScripts: 'dangerously' });
  window = dom.window;
  closePanel = () => {
    host.exports.GraphirmPanel.currentPanel.dispose();
    window.close();
  };
  window.fetch = pageFetch(html);
  window.Element.prototype.scrollIntoView = () => {};
  // The graph is not under test: every d3 call answers with something that can be called again.
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain });
  window.d3 = chain;
  window.marked = { parse: (text) => text };
  window.DOMPurify = {
    sanitize: (text) => Object.assign(window.document.createElement('div'), { textContent: text }),
  };
  window.acquireVsCodeApi = () => ({ postMessage: (msg) => toHost(structuredClone(msg)) });
  window.eval(pageCode);
  if (created) {
    await settle(); // the list arrives first
    panel.webview.postMessage({ type: 'session_created', session: { id: 's1', agent: 'a', status: 'running' } });
  }
  await settle();

  const document = window.document;
  return {
    html,
    reopen: async () => {
      await toHost({ type: 'select_session', id: 's1' });
      await settle();
    },
    list: () => document.getElementById('session-select'),
    /** Pick from the list. As in a browser, picking what is already selected does nothing. */
    choose: async (id) => {
      const list = document.getElementById('session-select');
      if (list.value === id) return;
      list.value = id;
      list.dispatchEvent(new window.Event('change'));
      await settle();
    },
    cards: () => document.querySelectorAll('.hitl-approval-card').length,
    ask: (over = {}) =>
      serverEvent('awaiting_approval', {
        node_id: 'n1',
        tool_name: 'bash',
        arguments: { command: 'ls' },
        is_pause: false,
        ...over,
      }),
    card: () => document.querySelector('.hitl-approval-card'),
    pauseButton: () => document.getElementById('hitl-pause-btn'),
    type: (selector, text) => (document.querySelector(selector).value = text),
    click: async (selector) => {
      document.querySelector(selector).click();
      await settle();
    },
  };
}

/** Let the requests on this machine finish. */
const settle = () => new Promise((done) => setTimeout(done, 60));

const ACTION = '/api/graph/s1/node/n1/action';

test('approve reaches the server, and then the card says so', async () => {
  const page = await openPanel();
  await page.ask();
  assert.match(page.card().textContent, /bash[^]*"command": "ls"/);
  await page.click('.hitl-approve');
  assert.deepEqual(received, [{ url: ACTION, key: 'Bearer test-key', body: { action: 'approve' } }]);
  assert.match(page.card().textContent, /Approved/);
});

test('reject sends the reason', async () => {
  const page = await openPanel();
  await page.ask();
  await page.click('.hitl-reject');
  page.type('.hitl-reason', 'too risky');
  await page.click('.hitl-reject-confirm');
  assert.deepEqual(received.map((r) => [r.url, r.body]), [[ACTION, { action: 'reject', reason: 'too risky' }]]);
  assert.match(page.card().textContent, /Rejected: too risky/);
});

test('modify sends the changed arguments', async () => {
  const page = await openPanel();
  await page.ask();
  await page.click('.hitl-modify');
  page.type('.hitl-args-edit', '{"command":"pwd"}');
  await page.click('.hitl-modify-confirm');
  assert.deepEqual(received.map((r) => [r.url, r.body]), [
    [ACTION, { action: 'modify', modified_args: { command: 'pwd' } }],
  ]);
  assert.match(page.card().textContent, /Modified and approved/);
});

test('arguments that are not JSON are refused on the card', async () => {
  const page = await openPanel();
  await page.ask();
  await page.click('.hitl-modify');
  page.type('.hitl-args-edit', '{"command":');
  await page.click('.hitl-modify-confirm');
  assert.deepEqual(received, []);
  assert.match(page.card().textContent, /not valid JSON/);
});

test('pause and resume reach the server', async () => {
  const page = await openPanel();
  await page.click('#hitl-pause-btn');
  assert.match(page.pauseButton().textContent, /Resume/);
  await page.click('#hitl-pause-btn');
  assert.match(page.pauseButton().textContent, /Pause/);
  assert.deepEqual(received.map((r) => r.url), ['/api/sessions/s1/pause', '/api/sessions/s1/resume']);
});

test('resume on the card of a paused session reaches the server', async () => {
  const page = await openPanel();
  await page.ask({ node_id: 's1', tool_name: '', is_pause: true });
  await page.click('.hitl-resume');
  assert.deepEqual(received.map((r) => r.url), ['/api/sessions/s1/resume']);
  assert.match(page.card().textContent, /Resumed/);
  assert.match(page.pauseButton().textContent, /Pause/);
});

test('a refused approval is shown as a failure and can be tried again', async () => {
  const page = await openPanel();
  await page.ask();
  answer = [500, 'broken'];
  await page.click('.hitl-approve');
  assert.doesNotMatch(page.card().textContent, /Approved/);
  assert.match(page.card().textContent, /Failed.*500/);
  answer = [204, ''];
  await page.click('.hitl-approve');
  assert.match(page.card().textContent, /Approved/);
});

test('a refused pause leaves the button on Pause and says that it failed', async () => {
  const page = await openPanel();
  answer = [500, 'broken'];
  await page.click('#hitl-pause-btn');
  assert.match(page.pauseButton().textContent, /Pause.*failed/);
  answer = [204, ''];
  await page.click('#hitl-pause-btn');
  assert.match(page.pauseButton().textContent, /Resume/);
});

test('a waiting card stays when the messages are refreshed, and goes when the agent ends', async () => {
  const page = await openPanel();
  await page.ask();
  await serverEvent('graph_update', {});
  assert.ok(page.card(), 'the refresh removed the card');
  await page.click('.hitl-approve');
  assert.equal(received.length, 1);

  await page.ask({ node_id: 'n2' });
  await serverEvent('agent_end', {});
  assert.equal(page.card(), null);
});

const REQUEST = { node_id: 'n1', tool_name: 'bash', arguments: { command: 'ls' }, is_pause: false };

test('opening a session shows the approval it waits for, once, and it can be answered', async () => {
  const page = await openPanel();
  waiting = REQUEST;
  await page.reopen();
  assert.equal(page.cards(), 1);
  assert.match(page.card().textContent, /bash[^]*"command": "ls"/);
  await page.click('.hitl-approve');
  assert.deepEqual(received.map((r) => [r.url, r.body]), [[ACTION, { action: 'approve' }]]);
  assert.match(page.card().textContent, /Approved/);
});

test('the only session can be opened from the list, and shows the approval it waits for', async () => {
  sessions = [{ id: 's1', agent: 'a', status: 'running' }];
  waiting = REQUEST;
  const page = await openPanel({ created: false });
  assert.equal(page.list().value, '', 'a session shows as selected, but none is open');
  await page.choose('s1');
  assert.equal(page.list().value, 's1');
  assert.equal(page.cards(), 1);
  await page.click('.hitl-approve');
  assert.deepEqual(received.map((r) => [r.url, r.body]), [[ACTION, { action: 'approve' }]]);
});

test('a session created while others are listed shows as selected', async () => {
  sessions = [{ id: 's0', agent: 'a', status: 'idle' }];
  const page = await openPanel();
  assert.equal(page.list().value, 's1');
});

test('opening a paused session shows its card and the Resume button', async () => {
  const page = await openPanel();
  waiting = { node_id: 's1', tool_name: 'pause', arguments: {}, is_pause: true };
  await page.reopen();
  assert.equal(page.cards(), 1);
  assert.match(page.pauseButton().textContent, /Resume/);
});

test('an approval announced while the connection was lost shows after reconnecting', async () => {
  const page = await openPanel();
  waiting = REQUEST;
  stream.destroy();
  await new Promise((done) => setTimeout(done, 1300)); // the first retry comes after 1 s
  assert.equal(page.cards(), 1);
});

test('a session with nothing waiting shows no card', async () => {
  const page = await openPanel();
  await page.reopen();
  assert.equal(page.cards(), 0);
});

test('the page holds neither the key nor a way to call the server', async () => {
  const { html } = await openPanel();
  assert.ok(!html.includes('test-key') && !html.includes(baseUrl));
  assert.doesNotMatch(readFileSync(root + 'media/chat.js', 'utf8'), /\bfetch\(/);
});
