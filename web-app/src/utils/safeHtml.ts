/**
 * The only way text becomes HTML in this app. Replies and tool results are not trusted: they come from a model, a file
 * or a web page, and a script in them could read the stored key.
 */
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import hljs from '../components/nodes/hljs-core.ts';

marked.setOptions({ gfm: true, breaks: true });

/** HTML that went through `sanitizeHtml`. A plain string does not have this type, so the compiler catches a missed call. */
export type SanitizedHtml = string & { readonly __sanitized: true };

function escapeHtml(text: string): SanitizedHtml {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;') as SanitizedHtml;
}

/** Remove scripts, event handlers, unsafe links, styles, embedded pages and form fields. */
export function sanitizeHtml(html: string): SanitizedHtml {
  // Without a real page DOMPurify returns its input unchanged.
  if (!DOMPurify.isSupported) return escapeHtml(html);
  const body = DOMPurify.sanitize(html, {
    USE_PROFILES: { html: true },
    FORBID_TAGS: ['style', 'form', 'button', 'select', 'textarea'],
    FORBID_ATTR: ['style'],
    ALLOW_DATA_ATTR: false,
    RETURN_DOM: true,
  });
  if (!body) return escapeHtml(html);
  // Markdown task lists use disabled checkboxes. Any other field could pose as a sign-in box.
  for (const input of body.querySelectorAll('input')) {
    if (input.getAttribute('type') === 'checkbox') input.setAttribute('disabled', '');
    else input.remove();
  }
  return body.innerHTML as SanitizedHtml;
}

export function renderMarkdown(content: string): SanitizedHtml {
  try {
    return sanitizeHtml(marked.parse(content, { async: false }));
  } catch {
    return `<pre>${escapeHtml(content)}</pre>` as SanitizedHtml;
  }
}

export function highlightCode(code: string, language?: string): SanitizedHtml {
  const highlighted =
    language && hljs.getLanguage(language)
      ? hljs.highlight(code, { language })
      : hljs.highlightAuto(code);
  return sanitizeHtml(highlighted.value);
}
