import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { JSDOM } from 'jsdom';

// DOMPurify looks for a page when it is loaded.
Object.assign(globalThis, { window: new JSDOM('').window });
const { highlightCode, renderMarkdown, sanitizeHtml } = await import('./safeHtml.ts');

/** The HTML as a browser would build it. */
function build(html: string) {
  return new JSDOM(`<body>${html}</body>`).window.document.body;
}

const ATTACKS = [
  '<script>steal()</script>',
  '<img src=x onerror="steal()">',
  '<IMG SRC=x OnErRoR=steal()>',
  '<svg onload="steal()"><script>steal()</script></svg>',
  '<math><mtext><table><mglyph><style><img src=x onerror=steal()>',
  '<a href="javascript:steal()">x</a>',
  '<a href="java\tscript:steal()">x</a>',
  '<a href="&#106;avascript:steal()">x</a>',
  '[x](javascript:steal())',
  '![x](javascript:steal())',
  '[x](data:text/html,<script>steal()</script>)',
  '<iframe srcdoc="<script>steal()</script>"></iframe>',
  '<object data="x"></object><embed src="x">',
  '<form action="https://other.example"><input type="password"><button>Sign in</button></form>',
  '<style>body{display:none}</style><p style="position:fixed">x</p>',
  '<meta http-equiv="refresh" content="0;url=https://other.example"><base href="https://other.example">',
  '```html\n<script>steal()</script>\n```',
];

function assertHarmless(html: string, from: string) {
  const body = build(html);
  assert.equal(
    body.querySelectorAll('script,style,iframe,object,embed,form,button,select,textarea,meta,base,link,svg,math')
      .length,
    0,
    `${from} -> ${html}`,
  );
  assert.equal(body.querySelectorAll('input:not([type=checkbox])').length, 0, from);
  for (const element of body.querySelectorAll('*')) {
    for (const { name, value } of element.attributes) {
      assert.ok(!name.startsWith('on') && name !== 'style' && name !== 'srcdoc', `${from} -> ${html}`);
      if (name === 'href') assert.doesNotMatch(value, /^\s*(java\s*script|data|vbscript):/i, from);
      if (name === 'src') assert.doesNotMatch(value, /^\s*java\s*script:/i, from);
    }
  }
}

test('Markdown with a script, an event handler or an unsafe link comes out harmless', () => {
  for (const attack of ATTACKS) assertHarmless(renderMarkdown(attack), attack);
});

test('code with a script, an event handler or an unsafe link comes out harmless and readable', () => {
  for (const attack of ATTACKS) {
    for (const language of [undefined, 'html', 'markdown', 'no-such-language']) {
      const html = highlightCode(attack, language);
      assertHarmless(html, attack);
      assert.equal(build(`<pre>${html}</pre>`).textContent, attack);
    }
  }
});

test('ordinary Markdown still renders', () => {
  const body = build(
    renderMarkdown(
      '# Title\n\n**bold** `code` [link](https://example.com)\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- [x] done\n\n```rust\nfn main() {}\n```\n\n<details><summary>more</summary>text</details>',
    ),
  );
  assert.equal(body.querySelector('h1')?.textContent, 'Title');
  assert.equal(body.querySelector('strong')?.textContent, 'bold');
  assert.equal(body.querySelector('a')?.getAttribute('href'), 'https://example.com');
  assert.equal(body.querySelectorAll('td').length, 2);
  assert.ok(body.querySelector('input[type=checkbox]')?.hasAttribute('disabled'));
  assert.equal(body.querySelector('pre code')?.className, 'language-rust');
  assert.ok(body.querySelector('details summary'));
});

test('highlighted code keeps its colours', () => {
  assert.match(highlightCode('fn main() {}', 'rust'), /class="hljs-keyword"/);
});

test('sanitizing twice changes nothing', () => {
  for (const attack of ATTACKS) {
    const once = sanitizeHtml(attack);
    assert.equal(sanitizeHtml(once), once);
  }
});

test('HTML is inserted in one place only, and it is sanitised there', () => {
  const src = join(import.meta.dirname, '..');
  const files = readdirSync(src, { recursive: true, encoding: 'utf8' }).filter(
    (name) => /\.tsx?$/.test(name) && !name.endsWith('.test.ts'),
  );
  assert.ok(files.length > 50);
  const inserting = files.filter((name) =>
    /dangerouslySetInnerHTML|insertAdjacentHTML|outerHTML|srcDoc|document\.write|innerHTML\s*=/.test(
      readFileSync(join(src, name), 'utf8'),
    ),
  );
  assert.deepEqual(inserting, [join('components', 'SafeHtml.tsx')]);
  assert.match(readFileSync(join(src, inserting[0]), 'utf8'), /html: SanitizedHtml;/);
  // Only the sanitiser itself may call a string sanitised.
  const claiming = files.filter((name) => /\bas SanitizedHtml\b/.test(readFileSync(join(src, name), 'utf8')));
  assert.deepEqual(claiming, [join('utils', 'safeHtml.ts')]);
});

test("the extension's panel sanitises what it renders as Markdown", () => {
  const media = join(import.meta.dirname, '../../../graphirm-vscode/media');
  const chat = readFileSync(join(media, 'chat.js'), 'utf8');
  const parsed = chat.match(/marked\.parse\(/g)?.length ?? 0;
  assert.ok(parsed > 0);
  assert.equal(chat.match(/DOMPurify\.sanitize\(marked\.parse\(/g)?.length, parsed);
  assert.match(
    readFileSync(join(media, 'index.html'), 'utf8'),
    /dompurify@\d+\.\d+\.\d+\/dist\/purify\.min\.js"\s+integrity="sha384-/,
  );
});
