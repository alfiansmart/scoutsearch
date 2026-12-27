import React, { useState } from 'react';
import { Copy, Check } from 'lucide-react';

/**
 * XSS-safe, zero-dependency Rich Markdown Renderer for ScoutSearch v7.0.
 * Renders headings, tables, fenced code blocks (with copy), lists, blockquotes,
 * bold/italic/inline code, safe http(s) links, and interactive [1]/[2] citation pills.
 */

const INLINE_RE =
  /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\[(\d{1,2})\])/g;

function renderInline(text, sourcesMap, onCitationClick, keyPrefix = 'in') {
  if (!text) return null;
  const nodes = [];
  let lastIdx = 0;
  let match;
  let partIdx = 0;
  INLINE_RE.lastIndex = 0;

  while ((match = INLINE_RE.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }
    const token = match[0];
    const k = `${keyPrefix}-${partIdx++}`;

    if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code key={k} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(<strong key={k}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(<em key={k}>{token.slice(1, -1)}</em>);
    } else if (match[2] && match[3]) {
      nodes.push(
        <a key={k} href={match[3]} target="_blank" rel="noopener noreferrer" className="md-link">
          {match[2]}
        </a>
      );
    } else if (match[4]) {
      const refNum = Number(match[4]);
      const src = sourcesMap?.get(refNum);
      if (src) {
        nodes.push(
          <button
            key={k}
            type="button"
            className="cite-pill"
            title={`${src.title || src.domain} (${src.domain || ''})`}
            onClick={() => {
              if (onCitationClick) onCitationClick(refNum, src);
              else if (src.url) window.open(src.url, '_blank', 'noopener,noreferrer');
            }}
          >
            {refNum}
          </button>
        );
      } else {
        nodes.push(
          <span key={k} className="cite-pill cite-pill-static">
            {refNum}
          </span>
        );
      }
    } else {
      nodes.push(token);
    }
    lastIdx = INLINE_RE.lastIndex;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }
  return nodes;
}

function CodeBlock({ lang, code }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };
  return (
    <div className="md-code-wrap">
      <div className="md-code-head">
        <span>{lang || 'code'}</span>
        <button type="button" className="md-code-copy" onClick={handleCopy}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="md-code-pre">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function isTableSeparator(line) {
  return /^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(line);
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((c) => c.trim());
}

export default function MarkdownView({ content, sources = [], onCitationClick, compact = false }) {
  if (!content) return null;

  const sourcesMap = new Map();
  (sources || []).forEach((s, idx) => {
    const ref = Number(s.ref_idx || idx + 1);
    sourcesMap.set(ref, s);
  });

  const lines = String(content).replace(/\r\n/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // 1. Fenced code block
    const fence = line.match(/^\s*```([a-zA-Z0-9_+#.-]*)\s*$/);
    if (fence) {
      const lang = fence[1] || '';
      const codeLines = [];
      i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push(<CodeBlock key={`code-${i}`} lang={lang} code={codeLines.join('\n')} />);
      continue;
    }

    // 2. Empty line
    if (!line.trim()) {
      i++;
      continue;
    }

    // 3. Headings
    const hm = line.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      const level = hm[1].length;
      const Tag = level === 1 ? 'h2' : level === 2 ? 'h3' : 'h4';
      blocks.push(
        <Tag key={`h-${i}`} className={`md-h md-h${level}`}>
          {renderInline(hm[2].trim(), sourcesMap, onCitationClick, `h-${i}`)}
        </Tag>
      );
      i++;
      continue;
    }

    // 4. Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      blocks.push(<hr key={`hr-${i}`} className="md-hr" />);
      i++;
      continue;
    }

    // 5. Markdown table
    if (line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headerCells = splitTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        bodyRows.push(splitTableRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={`tbl-${i}`} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headerCells.map((hc, ci) => (
                  <th key={ci}>{renderInline(hc, sourcesMap, onCitationClick, `th-${i}-${ci}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bodyRows.map((row, ri) => (
                <tr key={ri}>
                  {headerCells.map((_, ci) => (
                    <td key={ci}>
                      {renderInline(row[ci] || '', sourcesMap, onCitationClick, `td-${i}-${ri}-${ci}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // 6. Blockquote
    if (/^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push(
        <blockquote key={`bq-${i}`} className="md-quote">
          {renderInline(qLines.join(' '), sourcesMap, onCitationClick, `bq-${i}`)}
        </blockquote>
      );
      continue;
    }

    // 7. Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, '').trim());
        i++;
      }
      blocks.push(
        <ul key={`ul-${i}`} className="md-list">
          {items.map((it, idx) => (
            <li key={idx}>{renderInline(it, sourcesMap, onCitationClick, `ul-${i}-${idx}`)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // 8. Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, '').trim());
        i++;
      }
      blocks.push(
        <ol key={`ol-${i}`} className="md-list md-olist">
          {items.map((it, idx) => (
            <li key={idx}>{renderInline(it, sourcesMap, onCitationClick, `ol-${i}-${idx}`)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // 9. Paragraph
    const pLines = [line.trim()];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\s*(#{1,4}\s+|```|[-*•]\s+|\d+\.\s+|>\s?|[-*_]{3,}\s*$)/.test(lines[i]) &&
      !(lines[i].includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      pLines.push(lines[i].trim());
      i++;
    }
    blocks.push(
      <p key={`p-${i}`} className="md-p">
        {renderInline(pLines.join(' '), sourcesMap, onCitationClick, `p-${i}`)}
      </p>
    );
  }

  return <div className={`md-root ${compact ? 'md-compact' : ''}`}>{blocks}</div>;
}
