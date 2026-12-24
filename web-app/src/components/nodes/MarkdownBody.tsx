import { useMemo } from 'react';
import { renderMarkdown } from '../../utils/safeHtml';
import { SafeHtml } from '../SafeHtml';
import 'highlight.js/styles/github-dark.css';

interface MarkdownBodyProps {
  content: string;
  maxHeight?: number;
  /** Graph cards clip. The phone column lets the thread scroll instead. */
  bounded?: boolean;
}

export function MarkdownBody({ content, maxHeight = 400, bounded = true }: MarkdownBodyProps) {
  const html = useMemo(() => renderMarkdown(content), [content]);

  return (
    <SafeHtml
      as="div"
      html={html}
      className="markdown-body"
      style={
        bounded
          ? {
              maxHeight,
              overflowY: 'auto',
              fontSize: 12,
              lineHeight: 1.6,
              color: 'var(--fg)',
            }
          : undefined
      }
    />
  );
}
