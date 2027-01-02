import React, { useState, useRef, useMemo, useCallback } from 'react';
import {
  Sparkles,
  Send,
  ExternalLink,
  Copy,
  Check,
  Download,
  Zap,
  Database,
  FileText,
  Code2,
  Globe,
  Table2,
  Layers,
  ChevronDown,
  ChevronUp,
  Image as ImageIcon,
  Square,
} from 'lucide-react';
import MarkdownView from './MarkdownView.jsx';

const RESOLVE_EXAMPLES = [
  { label: 'ID Search', input: 'Djarum 76 aksara' },
  { label: 'arXiv PDF Tables', input: 'https://arxiv.org/pdf/1706.03762' },
  { label: 'FastAPI Docs', input: 'fastapi docs streaming response' },
  { label: 'Tech Search', input: 'python asyncio httpx streaming performance' },
  { label: 'TikTok Profile', input: 'https://www.tiktok.com/@tiktok' },
  {
    label: 'Multi-URL Batch',
    input: 'https://en.wikipedia.org/wiki/Information_retrieval\nhttps://arxiv.org/pdf/1706.03762',
  },
];

const KIND_META = {
  pdf_url: { label: 'PDF + Tables', tone: 'pdf' },
  social_url: { label: 'Social Extract', tone: 'amber' },
  github_docs: { label: 'Docs & Code', tone: 'accent' },
  web_url: { label: 'Web Extract', tone: 'accent' },
  batch_urls: { label: 'Parallel Batch', tone: 'accent' },
  social_query: { label: 'Social Search', tone: 'amber' },
  evidence_query: { label: 'Web Evidence', tone: 'accent' },
};

function previewClientIntent(raw) {
  const text = (raw || '').trim();
  if (!text) return null;
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const isUrl = (s) => /^https?:\/\/\S+$/i.test(s) || /^(?:www\.)?[a-z0-9-]+(?:\.[a-z]{2,})+(?:\/\S*)?$/i.test(s);
  if (lines.length >= 2 && lines.filter(isUrl).length >= 2) {
    return { kind: 'batch_urls', label: `${lines.filter(isUrl).length} URLs -> Parallel Batch` };
  }
  if (isUrl(text)) {
    const low = text.toLowerCase();
    if (low.endsWith('.pdf') || (low.includes('arxiv.org/pdf/') || low.includes('openreview.net/pdf'))) {
      return { kind: 'pdf_url', label: 'PDF -> C99 PDFium Tables' };
    }
    if (low.includes('tiktok.com') || low.includes('instagram.com')) {
      return { kind: 'social_url', label: 'Social -> Public Rehydration' };
    }
    if (/^https?:\/\/(?:www\.)?github\.com\/[^/\s]+\/[^/\s]+\/?$/i.test(text)) {
      return { kind: 'github_docs', label: 'GitHub -> Docs & Code' };
    }
    return { kind: 'web_url', label: 'URL -> C99 Readability + Auto-SPA' };
  }
  if (/^docs?[:/]\s*\S+/i.test(text) || /\b(docs?|documentation|api reference|snippet)\b/i.test(text)) {
    return { kind: 'github_docs', label: 'Docs -> MDX/Code Engine' };
  }
  if (/\b(tiktok|instagram|ig reels?|reels?)\b/i.test(text)) {
    return { kind: 'social_query', label: 'Social -> Live Discovery' };
  }
  return { kind: 'evidence_query', label: 'Query -> Hedged Fan-out + Grounding' };
}

function tableToCsv(table) {
  const cols = table.columns || [];
  const rows = table.rows || [];
  const esc = (v) => {
    const s = String(v ?? '');
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.map(esc).join(','), ...rows.map((r) => r.map(esc).join(','))].join('\n');
}

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function formatNum(n) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  const v = Number(n);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}K`;
  return String(v);
}

export default function ResolveView({ apiKey, onHealthRefresh }) {
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState(null);

  const [intent, setIntent] = useState(null);
  const [memoryHits, setMemoryHits] = useState([]);
  const [memoryMs, setMemoryMs] = useState(null);
  const [resultsPhase, setResultsPhase] = useState(null);
  const [results, setResults] = useState([]);
  const [enginesUsed, setEnginesUsed] = useState([]);
  const [images, setImages] = useState([]);
  const [instantCard, setInstantCard] = useState(null);
  const [knowledgePanel, setKnowledgePanel] = useState(null);
  const [evidenceCards, setEvidenceCards] = useState([]);
  const [answer, setAnswer] = useState('');
  const [doneMeta, setDoneMeta] = useState(null);

  const [expandedCards, setExpandedCards] = useState({});
  const [copiedId, setCopiedId] = useState(null);

  const abortRef = useRef(null);
  const inputRef = useRef(null);

  const livePreview = useMemo(() => previewClientIntent(input), [input]);

  const copyText = useCallback((id, text) => {
    if (!text) return;
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    });
  }, []);

  const stopStream = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setStreaming(false);
  }, []);

  const runResolve = useCallback(
    async (overrideInput) => {
      const raw = (typeof overrideInput === 'string' ? overrideInput : input).trim();
      if (!raw) return;
      if (typeof overrideInput === 'string') setInput(overrideInput);

      if (abortRef.current) abortRef.current.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      setStreaming(true);
      setError(null);
      setIntent(null);
      setMemoryHits([]);
      setMemoryMs(null);
      setResultsPhase(null);
      setResults([]);
      setEnginesUsed([]);
      setImages([]);
      setInstantCard(null);
      setKnowledgePanel(null);
      setEvidenceCards([]);
      setAnswer('');
      setDoneMeta(null);
      setExpandedCards({});

      try {
        const headers = {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        };
        if (apiKey && apiKey.trim().startsWith('sk_scout_')) {
          headers.Authorization = `Bearer ${apiKey.trim()}`;
        }

        const res = await fetch('/api/resolve/stream', {
          method: 'POST',
          headers,
          body: JSON.stringify({ input: raw, ground_top: 2, max_results: 8 }),
          signal: ctrl.signal,
        });

        if (!res.ok || !res.body) {
          const msg = await res.text().catch(() => `HTTP ${res.status}`);
          throw new Error(msg.slice(0, 300));
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        const handleEvent = (evName, payload) => {
          if (!payload) return;
          if (evName === 'intent') {
            setIntent(payload);
          } else if (evName === 'memory') {
            setMemoryHits(payload.items || []);
            setMemoryMs(payload.elapsed_ms ?? null);
          } else if (evName === 'results') {
            setResultsPhase(payload.phase || 'ranked');
            if (Array.isArray(payload.results)) setResults(payload.results);
            if (payload.engines_used) setEnginesUsed(payload.engines_used);
            else if (payload.engine) setEnginesUsed((prev) => (prev.includes(payload.engine) ? prev : [...prev, payload.engine]));
            if (Array.isArray(payload.images) && payload.images.length) setImages(payload.images);
            if (payload.instant_card) setInstantCard(payload.instant_card);
            if (payload.knowledge_panel) setKnowledgePanel(payload.knowledge_panel);
          } else if (evName === 'evidence') {
            const item = payload.item;
            if (!item) return;
            setEvidenceCards((prev) => {
              const exists = prev.findIndex((c) => c.url && c.url === item.url && c.title === item.title);
              if (exists >= 0) {
                const next = [...prev];
                next[exists] = { ...item, _elapsed_ms: payload.elapsed_ms };
                return next;
              }
              return [...prev, { ...item, _elapsed_ms: payload.elapsed_ms }];
            });
            // Also live-upgrade matching search result snippet
            setResults((prev) =>
              prev.map((r) =>
                r.url === item.url
                  ? {
                      ...r,
                      best_passage: item.best_passage || r.best_passage,
                      snippet: item.best_passage || r.snippet,
                      render_engine: item.render_engine,
                      escalated_from: item.escalated_from,
                      document_type: item.document_type,
                      table_count: item.table_count,
                    }
                  : r
              )
            );
          } else if (evName === 'answer') {
            if (payload.answer) setAnswer(payload.answer);
          } else if (evName === 'done') {
            setDoneMeta(payload);
            if (payload.answer && !answer) setAnswer(payload.answer);
            if (Array.isArray(payload.results) && payload.results.length) setResults(payload.results);
            if (Array.isArray(payload.engines_used) && payload.engines_used.length) setEnginesUsed(payload.engines_used);
            if (typeof onHealthRefresh === 'function') onHealthRefresh();
          } else if (evName === 'error') {
            setError(payload.detail || 'Resolve stream error');
          }
        };

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let sep = buffer.indexOf('\n\n');
          while (sep !== -1) {
            const block = buffer.slice(0, sep);
            buffer = buffer.slice(sep + 2);
            let evName = 'message';
            const dataLines = [];
            for (const line of block.split('\n')) {
              const clean = line.replace(/\r$/, '');
              if (clean.startsWith('event:')) evName = clean.slice(6).trim();
              else if (clean.startsWith('data:')) dataLines.push(clean.slice(5).trim());
            }
            if (dataLines.length) {
              try {
                handleEvent(evName, JSON.parse(dataLines.join('\n')));
              } catch {
                // ignore partial/malformed frame
              }
            }
            sep = buffer.indexOf('\n\n');
          }
        }
      } catch (err) {
        if (err?.name !== 'AbortError') {
          setError(err?.message || 'Request failed');
        }
      } finally {
        if (abortRef.current === ctrl) abortRef.current = null;
        setStreaming(false);
      }
    },
    [input, apiKey, onHealthRefresh]
  );

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      runResolve();
    }
  };

  const kindInfo = intent ? KIND_META[intent.kind] || { label: intent.kind, tone: 'accent' } : null;

  return (
    <div className="resolve-shell">
      <section className="panel resolve-omnibox-panel">
        <div className="resolve-omnibox-head">
          <div>
            <span className="resolve-eyebrow">
              <Sparkles size={13} />
              Single-Primitive Streaming Evidence Engine · Zero Mode Flags
            </span>
            <p className="resolve-subcopy">
              Drop anything — a question, webpage URL, arXiv PDF, TikTok/Instagram link, GitHub repo/docs query, or
              newline-separated URLs. Streams ranked results at ~130 ms while overlapping full-page extraction &amp;
              &lt;1 ms Semantic Evidence Memory recall.
            </p>
          </div>
          {livePreview && (
            <span className="resolve-detect-pill" title="Auto-detected route">
              <Zap size={12} />
              {livePreview.label}
            </span>
          )}
        </div>

        <div className="resolve-input-row">
          <textarea
            ref={inputRef}
            id="input-resolve-omnibox"
            className="resolve-textarea"
            rows={input.includes('\n') ? Math.min(5, input.split('\n').length + 1) : 2}
            placeholder="Ask anything, paste a PDF / webpage / TikTok / GitHub URL, or paste multiple URLs (one per line)... Press Enter to resolve, Shift+Enter for new line."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <div className="resolve-actions">
            {streaming ? (
              <button type="button" className="btn btn-secondary resolve-go-btn" onClick={stopStream}>
                <Square size={14} />
                Stop
              </button>
            ) : (
              <button
                id="btn-resolve-submit"
                type="button"
                className="btn btn-primary resolve-go-btn"
                onClick={() => runResolve()}
                disabled={!input.trim()}
              >
                <Send size={15} />
                Resolve
              </button>
            )}
          </div>
        </div>

        <div className="resolve-examples">
          <span className="resolve-examples-label">Try instant routes:</span>
          {RESOLVE_EXAMPLES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              className="chip"
              onClick={() => runResolve(ex.input)}
              disabled={streaming}
            >
              {ex.label}
            </button>
          ))}
        </div>
      </section>

      {error && (
        <div className="alert alert-danger" role="alert">
          <span>{error}</span>
        </div>
      )}

      {(intent || streaming || doneMeta) && (
        <div className="resolve-telemetry-bar">
          {kindInfo && (
            <span className={`resolve-badge resolve-badge-${kindInfo.tone}`}>
              {kindInfo.label}
            </span>
          )}
          {intent?.reason && <span className="resolve-reason">{intent.reason}</span>}
          <div className="resolve-metrics">
            {memoryMs !== null && (
              <span className="resolve-metric-pill resolve-metric-memory">
                <Database size={12} />
                Memory {memoryMs} ms
              </span>
            )}
            {doneMeta?.first_evidence_ms != null && (
              <span className="resolve-metric-pill resolve-metric-fast">
                <Zap size={12} />
                First evidence {doneMeta.first_evidence_ms} ms
              </span>
            )}
            {doneMeta?.total_ms != null && (
              <span className="resolve-metric-pill">Total {doneMeta.total_ms} ms</span>
            )}
            {streaming && (
              <span className="resolve-metric-pill resolve-metric-live">
                <span className="resolve-pulse" />
                Streaming live...
              </span>
            )}
            {doneMeta?.memory_stats?.chunks_indexed > 0 && (
              <span className="resolve-metric-pill">
                Memory pool: {doneMeta.memory_stats.chunks_indexed} chunks
              </span>
            )}
          </div>
        </div>
      )}

      {/* Phase 0: Instant Semantic Memory Recall (< 1 ms) */}
      {memoryHits.length > 0 && (
        <section className="panel resolve-memory-panel">
          <div className="resolve-section-head">
            <span className="resolve-section-title">
              <Database size={15} />
              Instant Semantic Evidence Memory Recall ({memoryMs ?? 0} ms)
            </span>
            <span className="resolve-muted">C99 512-dim subword cosine · recalled before web engines arrived</span>
          </div>
          <div className="resolve-memory-grid">
            {memoryHits.map((m, idx) => (
              <div key={`${m.url}-${idx}`} className="resolve-memory-card">
                <div className="resolve-card-meta">
                  <span className="resolve-domain">{m.domain}</span>
                  <span className="resolve-badge resolve-badge-accent">
                    {Math.round((m.memory_similarity || 0) * 100)}% match
                  </span>
                </div>
                <a href={m.url} target="_blank" rel="noopener noreferrer" className="resolve-card-title">
                  {m.title || m.url}
                  <ExternalLink size={12} />
                </a>
                <p className="resolve-passage">{m.best_passage || m.snippet}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Instant Card + Grounded Answer */}
      {(answer || instantCard || knowledgePanel) && (
        <section className="panel resolve-answer-panel">
          <div className="resolve-section-head">
            <span className="resolve-section-title">
              <Sparkles size={15} />
              Grounded Synthesis
            </span>
            {answer && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => copyText('answer', answer)}
              >
                {copiedId === 'answer' ? <Check size={13} /> : <Copy size={13} />}
                {copiedId === 'answer' ? 'Copied' : 'Copy'}
              </button>
            )}
          </div>
          {instantCard && (
            <div className="resolve-instant-card">
              <strong>{instantCard.title || instantCard.type}</strong>
              <div>{instantCard.value || instantCard.summary || instantCard.answer}</div>
            </div>
          )}
          {answer && <div className="resolve-answer-text">{answer}</div>}
          {knowledgePanel && (
            <div className="resolve-kp-strip">
              {knowledgePanel.thumbnail && (
                <img src={knowledgePanel.thumbnail} alt={knowledgePanel.title || ''} className="resolve-kp-thumb" />
              )}
              <div>
                <div className="resolve-kp-title">
                  {knowledgePanel.title}
                  {knowledgePanel.subtitle ? <span> · {knowledgePanel.subtitle}</span> : null}
                </div>
                <p className="resolve-kp-desc">{knowledgePanel.description}</p>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Compact On-Topic Images Strip */}
      {images.length > 0 && (
        <section className="panel resolve-images-panel">
          <div className="resolve-section-head">
            <span className="resolve-section-title">
              <ImageIcon size={15} />
              Visual Evidence ({images.length})
            </span>
          </div>
          <div className="resolve-images-strip">
            {images.slice(0, 6).map((img, i) => (
              <a
                key={`${img.url}-${i}`}
                href={img.source_url || img.url}
                target="_blank"
                rel="noopener noreferrer"
                className="resolve-image-tile"
                title={img.description || img.title || ''}
              >
                <img src={img.thumbnail || img.url} alt={img.description || ''} loading="lazy" />
              </a>
            ))}
          </div>
        </section>
      )}

      {/* Grounded Full-Page / PDF / Social / Docs Evidence Cards */}
      {evidenceCards.length > 0 && (
        <section className="resolve-evidence-section">
          <div className="resolve-section-head">
            <span className="resolve-section-title">
              <Layers size={15} />
              Grounded Evidence ({evidenceCards.length})
            </span>
            <span className="resolve-muted">Full-page C99 passages, PDFium tables, social stats &amp; code blocks</span>
          </div>
          <div className="resolve-evidence-list">
            {evidenceCards.map((card, idx) => {
              const cardKey = `${card.url || idx}-${idx}`;
              const isExpanded = !!expandedCards[cardKey];
              const sd = card.social_data;
              return (
                <article key={cardKey} className="panel resolve-evidence-card">
                  <div className="resolve-card-top">
                    <div className="resolve-card-meta">
                      <span className="resolve-domain">
                        {card.document_type === 'pdf' ? (
                          <FileText size={13} />
                        ) : card.document_type === 'docs' ? (
                          <Code2 size={13} />
                        ) : (
                          <Globe size={13} />
                        )}
                        {card.domain || 'source'}
                      </span>
                      {card.document_type && (
                        <span className={`resolve-badge ${card.document_type === 'pdf' ? 'resolve-badge-pdf' : 'resolve-badge-neutral'}`}>
                          {card.document_type.toUpperCase()}
                        </span>
                      )}
                      {card.render_engine && (
                        <span className="resolve-badge resolve-badge-neutral">{card.render_engine}</span>
                      )}
                      {card.escalated_from && (
                        <span className="resolve-badge resolve-badge-amber">
                          Auto-escalated from {card.escalated_from}
                        </span>
                      )}
                      {card.word_count > 0 && <span className="resolve-muted">{card.word_count.toLocaleString()} words</span>}
                      {card.table_count > 0 && (
                        <span className="resolve-badge resolve-badge-accent">
                          <Table2 size={11} />
                          {card.table_count} {card.table_count === 1 ? 'table' : 'tables'}
                        </span>
                      )}
                      {card._elapsed_ms != null && <span className="resolve-muted">{card._elapsed_ms} ms</span>}
                    </div>

                    <div className="resolve-card-btns">
                      {card.markdown && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => copyText(`md-${cardKey}`, card.markdown)}
                        >
                          {copiedId === `md-${cardKey}` ? <Check size={13} /> : <Copy size={13} />}
                          MD
                        </button>
                      )}
                      {card.markdown && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => setExpandedCards((p) => ({ ...p, [cardKey]: !p[cardKey] }))}
                        >
                          {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                          {isExpanded ? 'Hide full' : 'Read full'}
                        </button>
                      )}
                    </div>
                  </div>

                  {card.url ? (
                    <a href={card.url} target="_blank" rel="noopener noreferrer" className="resolve-card-title">
                      {card.title || card.url}
                      <ExternalLink size={13} />
                    </a>
                  ) : (
                    <div className="resolve-card-title">{card.title}</div>
                  )}

                  {/* Social Stats Strip */}
                  {sd && (
                    <div className="resolve-social-strip">
                      {sd.handle && <span>@{sd.handle.replace(/^@/, '')}</span>}
                      {sd.views != null && <span>Views: {formatNum(sd.views)}</span>}
                      {sd.likes != null && <span>Likes: {formatNum(sd.likes)}</span>}
                      {sd.comments != null && <span>Comments: {formatNum(sd.comments)}</span>}
                      {sd.shares != null && <span>Shares: {formatNum(sd.shares)}</span>}
                      {sd.followers != null && <span>Followers: {formatNum(sd.followers)}</span>}
                    </div>
                  )}

                  {/* Code Snippet Card (Docs) */}
                  {card.code ? (
                    <div className="resolve-code-wrap">
                      {card.excerpt && <p className="resolve-passage">{card.excerpt}</p>}
                      <div className="resolve-code-head">
                        <span>{card.language || 'code'}</span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => copyText(`code-${cardKey}`, card.code)}
                        >
                          {copiedId === `code-${cardKey}` ? <Check size={12} /> : <Copy size={12} />}
                          Copy code
                        </button>
                      </div>
                      <pre className="resolve-code-block">
                        <code>{card.code}</code>
                      </pre>
                    </div>
                  ) : (
                    <p className="resolve-passage">{card.best_passage || card.excerpt}</p>
                  )}

                  {/* Inline Structured PDF Tables with CSV / JSON Export */}
                  {Array.isArray(card.tables) && card.tables.length > 0 && (
                    <div className="resolve-tables-wrap">
                      {card.tables.map((tbl, tIdx) => {
                        const cols = tbl.columns || [];
                        const rows = tbl.rows || [];
                        const tId = `tbl-${cardKey}-${tIdx}`;
                        return (
                          <div key={tId} className="resolve-table-box">
                            <div className="resolve-table-head">
                              <span>
                                <Table2 size={13} />
                                Table {tIdx + 1}
                                {tbl.page ? ` (Page ${tbl.page})` : ''} · {cols.length} cols × {rows.length} rows
                              </span>
                              <div className="resolve-card-btns">
                                <button
                                  type="button"
                                  className="btn btn-ghost btn-sm"
                                  onClick={() => copyText(tId, tableToCsv(tbl))}
                                >
                                  {copiedId === tId ? <Check size={12} /> : <Copy size={12} />}
                                  CSV
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-ghost btn-sm"
                                  onClick={() =>
                                    downloadBlob(
                                      JSON.stringify(tbl.records || rows, null, 2),
                                      `table-${tIdx + 1}.json`,
                                      'application/json'
                                    )
                                  }
                                >
                                  <Download size={12} />
                                  JSON
                                </button>
                              </div>
                            </div>
                            <div className="resolve-table-scroll">
                              <table className="data-table">
                                <thead>
                                  <tr>
                                    {cols.map((c, ci) => (
                                      <th key={ci}>{c}</th>
                                    ))}
                                  </tr>
                                </thead>
                                <tbody>
                                  {rows.slice(0, 12).map((r, ri) => (
                                    <tr key={ri}>
                                      {r.map((cell, ci) => (
                                        <td key={ci}>{cell}</td>
                                      ))}
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {isExpanded && card.markdown && (
                    <div className="resolve-full-md">
                      <MarkdownView content={card.markdown} />
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Ranked Citations Stream (shows immediately on Phase 1 at ~120–300 ms) */}
      {results.length > 0 && intent?.kind !== 'pdf_url' && intent?.kind !== 'web_url' && intent?.kind !== 'social_url' && intent?.kind !== 'github_docs' && intent?.kind !== 'batch_urls' && (
        <section className="panel resolve-results-panel">
          <div className="resolve-section-head">
            <span className="resolve-section-title">
              <Globe size={15} />
              Ranked Citations ({results.length})
              {resultsPhase === 'initial' && <span className="resolve-badge resolve-badge-amber">Fast first paint</span>}
            </span>
            {enginesUsed.length > 0 && (
              <span className="resolve-muted">Engines: {enginesUsed.join(', ')}</span>
            )}
          </div>
          <div className="resolve-results-list">
            {results.map((r, i) => (
              <div key={`${r.url}-${i}`} className="resolve-result-row">
                <div className="resolve-card-meta">
                  <span className="resolve-rank-num">[{i + 1}]</span>
                  <span className="resolve-domain">{r.domain}</span>
                  {r.score != null && (
                    <span className="resolve-muted">score {Number(r.score).toFixed(2)}</span>
                  )}
                  {Array.isArray(r.sources) && r.sources.length > 0 && (
                    <span className="resolve-muted">· {r.sources.join(', ')}</span>
                  )}
                  {r.render_engine && (
                    <span className="resolve-badge resolve-badge-accent">Grounded</span>
                  )}
                </div>
                <a href={r.url} target="_blank" rel="noopener noreferrer" className="resolve-card-title">
                  {r.title || r.url}
                  <ExternalLink size={12} />
                </a>
                <p className="resolve-passage">{r.best_passage || r.snippet}</p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
