import { useMemo, type CSSProperties } from 'react';
import type { SanitizedHtml } from '../utils/safeHtml';

interface SafeHtmlProps {
  as: 'div' | 'code';
  html: SanitizedHtml;
  className?: string;
  style?: CSSProperties;
}

/** The only component that inserts HTML. Its type accepts nothing that has not been through `sanitizeHtml`. */
export function SafeHtml({ as: Tag, html, className, style }: SafeHtmlProps) {
  const inserted = useMemo(() => ({ __html: html }), [html]);
  return <Tag className={className} style={style} dangerouslySetInnerHTML={inserted} />;
}
