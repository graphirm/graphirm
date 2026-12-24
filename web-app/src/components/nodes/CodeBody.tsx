import { useMemo } from 'react';
import { highlightCode } from '../../utils/safeHtml';
import { SafeHtml } from '../SafeHtml';
import 'highlight.js/styles/github-dark.css';

interface CodeBodyProps {
  code: string;
  language?: string;
  maxHeight?: number;
}

export function CodeBody({ code, language, maxHeight = 400 }: CodeBodyProps) {
  const highlighted = useMemo(() => highlightCode(code, language), [code, language]);

  return (
    <pre
      style={{
        maxHeight,
        overflowY: 'auto',
        background: '#0d0d0d',
        borderRadius: 4,
        padding: '8px 10px',
        fontSize: 11,
        fontFamily: 'monospace',
        whiteSpace: 'pre',
        overflowX: 'auto',
        margin: 0,
      }}
    >
      <SafeHtml as="code" html={highlighted} style={{ color: '#d4d4d4' }} />
    </pre>
  );
}
