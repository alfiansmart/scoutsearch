import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import {
  Search,
  FileText,
  Compass,
  Network,
  Gauge,
  Code2,
  Bookmark,
  ExternalLink,
  Copy,
  Check,
  Trash2,
  KeyRound,
  LogIn,
  LogOut,
  X,
  Play,
  Sparkles,
  RefreshCw,
  ThumbsUp,
  Ban,
  Globe,
  Layers,
  ShieldAlert,
  Image as ImageIcon,
  Clock,
  BookOpen,
  TrendingUp,
  ArrowRightLeft,
  Calculator,
  Download,
  CloudSun,
  Languages,
  Video,
  Newspaper,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  Braces,
  Server,
  Sun,
  Moon,
  Table2,
  Activity,
  Send,
  CornerDownRight,
} from 'lucide-react';
import { onAuthStateChanged } from 'firebase/auth';
import {
  collection,
  query as fsQuery,
  where,
  onSnapshot,
  addDoc,
  deleteDoc,
  doc,
} from 'firebase/firestore';
import {
  auth,
  db,
  OperationType,
  handleFirestoreError,
  signInWithGoogle,
  signOutUser,
  getStandaloneUrl,
  isEmbeddedPreview,
} from './firebase.js';
import MarkdownView from './MarkdownView.jsx';
import ResolveView from './ResolveView.jsx';

const TABS = [
  { id: 'resolve', label: 'Resolve', icon: Sparkles },
  { id: 'search', label: 'Web Search', icon: Search },
  { id: 'research', label: 'Deep Research', icon: BookOpen },
  { id: 'extract', label: 'Extract & PDF', icon: FileText },
  { id: 'batch', label: 'Batch & CSV', icon: Table2 },
  { id: 'crawl', label: 'Crawl & Map', icon: Network },
  { id: 'similar', label: 'Find Similar', icon: Compass },
  { id: 'benchmarks', label: 'Benchmarks', icon: Gauge },
  { id: 'api', label: 'API & MCP', icon: Code2 },
];

const OPERATOR_CHIPS = [
  { label: 'site:', insert: 'site:wikipedia.org ', title: 'Restrict results to a specific domain' },
  { label: 'filetype:pdf', insert: 'filetype:pdf ', title: 'Filter for PDF documents & papers' },
  { label: '"exact"', insert: '"exact phrase" ', title: 'Enforce exact quoted phrase' },
  { label: '-exclude', insert: '-pinterest ', title: 'Exclude a term or domain' },
];

const SEARCH_EXAMPLES = [
  'Cuaca Jakarta hari ini',
  'NVDA stock price',
  '100 USD to IDR',
  'Djarum 76 aksara',
  'tiktok djarum 76 aksara',
  'Translate selamat pagi to Japanese',
  'site:arxiv.org filetype:pdf transformer',
  'Kereta cepat Whoosh Jakarta Bandung',
  'Albert Einstein',
];

const RESEARCH_EXAMPLES = [
  'FastAPI vs Flask performance 2026',
  'AI adoption in Indonesian banking 2026',
  'Transformer attention mechanism complexity arxiv',
  'PostgreSQL vs MongoDB for modern web apps',
];

const EXTRACT_PRESETS = [
  { label: 'TikTok Video', url: 'https://www.tiktok.com/@tiktok/video/7106594312292453675' },
  { label: 'TikTok Profile', url: 'https://www.tiktok.com/@tiktok' },
  { label: 'Instagram Post', url: 'https://www.instagram.com/p/DLNsnpUTdVS/' },
  { label: 'Instagram Reel', url: 'https://www.instagram.com/p/DhVmvxHO0nN/' },
  { label: 'arXiv PDF (Attention)', url: 'https://arxiv.org/pdf/1706.03762' },
  { label: 'Wikipedia IR', url: 'https://en.wikipedia.org/wiki/Information_retrieval' },
  { label: 'Next.js SPA', url: 'https://nextjs.org/docs' },
];

const SCHEMA_PRESETS = [
  {
    label: 'Social Metrics (TT/IG)',
    schema: JSON.stringify(
      {
        platform: 'string',
        handle: 'string',
        verified: 'boolean',
        views: 'number',
        likes: 'number',
        comments: 'number',
        followers: 'number',
        caption: 'string',
        hashtags: ['string'],
      },
      null,
      2
    ),
  },
  {
    label: 'Product & Price',
    schema: JSON.stringify({ name: 'string', brand: 'string', price: 'number', currency: 'string', in_stock: 'boolean', rating: 'number', specs: ['string'] }, null, 2),
  },
  {
    label: 'Article Metadata',
    schema: JSON.stringify({ headline: 'string', author: 'string', publisher: 'string', published_date: 'string', summary: 'string' }, null, 2),
  },
  {
    label: 'Contacts & FAQs',
    schema: JSON.stringify({ title: 'string', emails: ['string'], phones: ['string'], faqs: ['object'] }, null, 2),
  },
];

const BATCH_WEBSET_PRESETS = [
  {
    label: 'TikTok & IG Batch',
    urls: [
      'https://www.tiktok.com/@tiktok/video/7106594312292453675',
      'https://www.tiktok.com/@tiktok',
      'https://www.instagram.com/p/DLNsnpUTdVS/',
      'https://www.instagram.com/p/DhVmvxHO0nN/',
    ].join('\n'),
    schema: JSON.stringify(
      { platform: 'string', handle: 'string', views: 'number', likes: 'number', followers: 'number', caption: 'string' },
      null,
      2
    ),
  },
  {
    label: 'Vector DBs Comparison',
    query: 'open source vector databases qdrant milvus pgvector',
    schema: JSON.stringify({ name: 'string', summary: 'string', author: 'string', published_date: 'string' }, null, 2),
  },
  {
    label: 'EV Cars Indonesia',
    query: 'harga mobil listrik BYD Wuling Hyundai Indonesia 2026',
    schema: JSON.stringify({ name: 'string', brand: 'string', price: 'number', currency: 'string', summary: 'string' }, null, 2),
  },
  {
    label: 'Python Web Frameworks',
    query: 'FastAPI Litestar Django Starlette benchmark',
    schema: JSON.stringify({ headline: 'string', publisher: 'string', published_date: 'string', summary: 'string' }, null, 2),
  },
];

const CRAWL_EXAMPLES = [
  { label: 'Wikipedia IR', url: 'https://en.wikipedia.org/wiki/Information_retrieval', instructions: 'ranking models and search evaluation' },
  { label: 'Whoosh KCIC', url: 'https://kcic.co.id', instructions: 'jadwal tiket rute harga kereta cepat' },
  { label: 'Hono Docs', url: 'https://hono.dev/docs/', instructions: 'middleware routing getting started' },
  { label: 'Next.js Docs', url: 'https://nextjs.org/docs', instructions: 'app router route handlers' },
];

function formatDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function formatCompactCount(n) {
  if (n == null || Number.isNaN(Number(n))) return '—';
  const v = Number(n);
  if (v >= 1_000_000_000) return `${(v / 1_000_000_000).toFixed(1)}B`;
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 10_000) return `${(v / 1_000).toFixed(1)}K`;
  return v.toLocaleString();
}

function RichSnippetBar({ snippet }) {
  if (!snippet || !snippet.type) return null;
  const chips = [];
  if (snippet.type.startsWith('TikTok') || snippet.type.startsWith('Instagram')) {
    if (snippet.author) chips.push({ text: `${snippet.author}${snippet.verified ? ' ✓' : ''}`, accent: true });
    if (snippet.views != null) chips.push({ text: `${formatCompactCount(snippet.views)} views`, accent: true });
    if (snippet.likes != null) chips.push({ text: `${formatCompactCount(snippet.likes)} likes`, accent: true });
    if (snippet.comments != null) chips.push({ text: `${formatCompactCount(snippet.comments)} comments`, accent: false });
    if (snippet.followers != null) chips.push({ text: `${formatCompactCount(snippet.followers)} followers`, accent: false });
    if (snippet.published_date) chips.push({ text: snippet.published_date, accent: false });
  } else if (snippet.type === 'Product') {
    if (snippet.formatted_price) chips.push({ text: snippet.formatted_price, accent: true });
    if (snippet.rating != null) {
      chips.push({
        text: `★ ${snippet.rating}${snippet.review_count ? ` (${snippet.review_count})` : ''}`,
        accent: true,
      });
    }
    if (snippet.in_stock === true) chips.push({ text: 'In Stock', accent: true });
    else if (snippet.in_stock === false) chips.push({ text: 'Out of Stock', accent: false });
    if (snippet.brand) chips.push({ text: snippet.brand, accent: false });
  } else if (snippet.type === 'Article') {
    if (snippet.author) chips.push({ text: `By ${snippet.author}`, accent: false });
    if (snippet.published_date) chips.push({ text: snippet.published_date, accent: false });
    if (snippet.section) chips.push({ text: snippet.section, accent: false });
  } else if (snippet.type === 'Recipe') {
    if (snippet.rating != null) chips.push({ text: `★ ${snippet.rating}`, accent: true });
    if (snippet.total_time) chips.push({ text: snippet.total_time, accent: false });
    if (snippet.calories) chips.push({ text: snippet.calories, accent: false });
  } else if (snippet.type === 'Event') {
    if (snippet.start_date) chips.push({ text: snippet.start_date.slice(0, 10), accent: true });
    if (snippet.location) chips.push({ text: snippet.location, accent: false });
    if (snippet.formatted_price) chips.push({ text: snippet.formatted_price, accent: true });
  } else if (snippet.type === 'FAQPage') {
    chips.push({ text: `${snippet.faq_count || 1} FAQ(s) indexed`, accent: false });
  }
  if (!chips.length) return null;
  return (
    <div className="rich-snippet-bar" aria-label="Schema.org rich metadata">
      <span className="rich-chip neutral">{snippet.type}</span>
      {chips.map((c, idx) => (
        <span key={idx} className={`rich-chip ${c.accent ? '' : 'neutral'}`}>
          {c.text}
        </span>
      ))}
    </div>
  );
}

function SocialCardView({ social, url, onExtractUrl }) {
  const [showEmbed, setShowEmbed] = useState(false);
  const [activePostEmbed, setActivePostEmbed] = useState(null);
  if (!social || !social.platform) return null;
  const isTikTok = social.platform === 'tiktok';
  const handle = social.author_handle || social.handle || '';
  const name = social.author_name || social.display_name || (handle ? `@${handle}` : isTikTok ? 'TikTok' : 'Instagram');
  const isProfile = social.content_type === 'profile';
  const recentPosts = Array.isArray(social.recent_items) ? social.recent_items.filter((it) => it && it.url) : [];

  const stats = [];
  if (isProfile) {
    if (social.followers != null) stats.push(['Followers', formatCompactCount(social.followers)]);
    if (social.following != null) stats.push(['Following', formatCompactCount(social.following)]);
    if (social.total_likes != null) stats.push(['Total Likes', formatCompactCount(social.total_likes)]);
    if (social.videos != null) stats.push(['Videos', formatCompactCount(social.videos)]);
    if (social.posts != null) stats.push(['Posts', formatCompactCount(social.posts)]);
  } else {
    if (social.views != null) stats.push(['Views', formatCompactCount(social.views)]);
    if (social.likes != null) stats.push(['Likes', formatCompactCount(social.likes)]);
    if (social.comments != null) stats.push(['Comments', formatCompactCount(social.comments)]);
    if (social.shares != null) stats.push(['Shares', formatCompactCount(social.shares)]);
    if (social.saves != null) stats.push(['Saves', formatCompactCount(social.saves)]);
    if (social.author_followers != null) stats.push(['Followers', formatCompactCount(social.author_followers)]);
    if (social.author_posts != null) stats.push(['Posts', formatCompactCount(social.author_posts)]);
    if (social.duration_s) stats.push(['Duration', `${social.duration_s}s`]);
  }

  const captionText = social.caption || social.bio || '';
  const activePostObj = activePostEmbed != null ? recentPosts[activePostEmbed] : null;

  return (
    <div className="social-card" aria-label={`${isTikTok ? 'TikTok' : 'Instagram'} extracted metadata`}>
      <div className="social-card-top">
        <div className="social-card-main">
          <div className="social-card-header">
            <span className={`badge ${isTikTok ? 'social-badge-tt' : 'social-badge-ig'}`}>
              {isTikTok ? 'TikTok' : 'Instagram'} · {(social.content_type || 'post').toUpperCase()}
            </span>
            <span className="social-author-name">{name}</span>
            {social.verified && <span className="badge badge-ok">✓ Verified</span>}
            {handle && <span className="social-author-handle">@{handle}</span>}
            {(social.published_at || social.published_label) && (
              <span className="social-author-handle">· {social.published_at || social.published_label}</span>
            )}
          </div>

          {stats.length > 0 && (
            <div className="social-stats-grid">
              {stats.map(([lbl, val]) => (
                <div key={lbl} className="social-stat-box">
                  <div className="social-stat-label">{lbl}</div>
                  <div className="social-stat-val">{val}</div>
                </div>
              ))}
            </div>
          )}

          {captionText && <div className="social-caption">{captionText}</div>}

          {social.music && (
            <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
              <strong>Audio:</strong> {social.music}
            </div>
          )}

          {social.hashtags?.length > 0 && (
            <div className="social-tags">
              {social.hashtags.slice(0, 12).map((tag) => (
                <span key={tag} className="social-tag">#{tag}</span>
              ))}
            </div>
          )}

          <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap', alignItems: 'center' }}>
            {social.embed_url && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowEmbed((v) => !v)}
              >
                <Play size={13} />
                {showEmbed ? 'Hide Embed Player' : 'Open Embed Player'}
              </button>
            )}
            <a href={url} target="_blank" rel="noopener noreferrer" className="btn btn-ghost btn-sm">
              Open Original <ExternalLink size={12} />
            </a>
          </div>
        </div>

        {social.thumbnail_url && (
          <img
            src={social.thumbnail_url}
            alt={name}
            className="social-thumb"
            loading="lazy"
            referrerPolicy="no-referrer"
            onError={(ev) => {
              ev.currentTarget.style.display = 'none';
            }}
          />
        )}
      </div>

      {recentPosts.length > 0 && (
        <div className="social-posts-section">
          <div className="social-posts-heading">
            Public Posts &amp; Videos ({recentPosts.length})
          </div>
          <div className="social-posts-grid">
            {recentPosts.map((post, idx) => {
              const postLabel = (post.caption || post.title || post.url || '').trim();
              const isPlaying = activePostEmbed === idx;
              return (
                <div key={post.url || idx} className="social-post-item">
                  <div className="social-post-row">
                    {post.thumbnail_url && (
                      <img
                        src={post.thumbnail_url}
                        alt={postLabel.slice(0, 60) || 'Post cover'}
                        className="social-post-thumb"
                        loading="lazy"
                        referrerPolicy="no-referrer"
                        onError={(ev) => {
                          ev.currentTarget.style.display = 'none';
                        }}
                      />
                    )}
                    <div className="social-post-body">
                      <a
                        href={post.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="social-post-title"
                      >
                        {postLabel.slice(0, 120) || post.url}
                      </a>
                      <div className="social-post-meta">
                        {post.content_type && (
                          <span className="rich-chip neutral">{post.content_type.toUpperCase()}</span>
                        )}
                        {post.likes != null && (
                          <span className="rich-chip">♥ {formatCompactCount(post.likes)}</span>
                        )}
                        {post.comments != null && (
                          <span className="rich-chip neutral">💬 {formatCompactCount(post.comments)}</span>
                        )}
                        {post.published_label && (
                          <span className="social-author-handle">{post.published_label}</span>
                        )}
                      </div>
                      <div className="social-post-actions">
                        {post.embed_url && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setActivePostEmbed(isPlaying ? null : idx)}
                          >
                            <Play size={12} />
                            {isPlaying ? 'Hide' : 'Play'}
                          </button>
                        )}
                        {onExtractUrl && (
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => onExtractUrl(post.url)}
                          >
                            <FileText size={12} />
                            Extract
                          </button>
                        )}
                        <a
                          href={post.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="btn btn-ghost btn-sm"
                        >
                          Open <ExternalLink size={11} />
                        </a>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          {activePostObj?.embed_url && (
            <div className="social-embed-wrap">
              <iframe
                className="social-embed-frame"
                src={activePostObj.embed_url}
                title={activePostObj.title || `${name} post embed`}
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                allowFullScreen
              />
            </div>
          )}
        </div>
      )}

      {social.note && (
        <div className="alert alert-info" style={{ marginTop: 10, marginBottom: 0, fontSize: 12 }}>
          <span>{social.note}</span>
        </div>
      )}

      {showEmbed && social.embed_url && (
        <div className="social-embed-wrap">
          <iframe
            className="social-embed-frame"
            src={social.embed_url}
            title={`${name} embed`}
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowFullScreen
          />
        </div>
      )}
    </div>
  );
}

function pdfCsvCell(val) {
  const s = val == null ? '' : String(val);
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const href = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = href;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(href), 1500);
}

function PdfTablesView({ tables, docTitle, copiedId, onCopy }) {
  const [expanded, setExpanded] = useState({});
  if (!Array.isArray(tables) || tables.length === 0) return null;

  const slug = String(docTitle || 'pdf')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 36) || 'pdf';

  const downloadTableCsv = (tbl, idx) => {
    const cols = Array.isArray(tbl.columns) ? tbl.columns : [];
    const rows = Array.isArray(tbl.rows) ? tbl.rows : [];
    const lines = [];
    if (cols.length) lines.push(cols.map(pdfCsvCell).join(','));
    for (const r of rows) {
      lines.push((Array.isArray(r) ? r : []).map(pdfCsvCell).join(','));
    }
    triggerBlobDownload(
      `${slug}-p${tbl.page || 1}-table-${idx + 1}.csv`,
      lines.join('\r\n'),
      'text/csv;charset=utf-8'
    );
  };

  const downloadAllJson = () => {
    triggerBlobDownload(
      `${slug}-tables.json`,
      JSON.stringify(tables, null, 2),
      'application/json;charset=utf-8'
    );
  };

  return (
    <div className="pdf-tables-section">
      <div className="pdf-tables-toolbar">
        <div className="pdf-tables-title">
          <Table2 size={14} />
          <span>Structured PDF Tables ({tables.length})</span>
          <span className="badge badge-ok">C99 Native JSON / CSV</span>
        </div>
        {tables.length > 1 && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={downloadAllJson}
          >
            <Download size={13} />
            All Tables JSON
          </button>
        )}
      </div>

      <div className="pdf-tables-grid">
        {tables.map((tbl, idx) => {
          const cols = Array.isArray(tbl.columns) ? tbl.columns : [];
          const rows = Array.isArray(tbl.rows) ? tbl.rows : [];
          const isExp = !!expanded[idx];
          const previewRows = isExp || rows.length <= 10 ? rows : rows.slice(0, 10);
          const copyKey = `pdf-tbl-${slug}-${idx}`;
          const jsonPayload = JSON.stringify(
            Array.isArray(tbl.records) && tbl.records.length ? tbl.records : rows,
            null,
            2
          );

          return (
            <div key={idx} className="pdf-table-card">
              <div className="pdf-table-head">
                <div className="pdf-table-meta">
                  <strong>Table {idx + 1}</strong>
                  <span className="badge badge-pdf">Page {tbl.page || 1}</span>
                  <span className="badge badge-neutral">
                    {tbl.row_count ?? rows.length} × {tbl.col_count ?? cols.length}
                  </span>
                </div>
                <div className="pdf-table-actions">
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => downloadTableCsv(tbl, idx)}
                  >
                    <Download size={13} />
                    CSV
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => onCopy(jsonPayload, copyKey)}
                  >
                    {copiedId === copyKey ? <Check size={13} /> : <Braces size={13} />}
                    {copiedId === copyKey ? 'Copied' : 'JSON'}
                  </button>
                </div>
              </div>

              <div className="md-table-wrap" style={{ margin: 0, borderRadius: 0, border: 'none', borderTop: '1px solid var(--border)' }}>
                <table className="md-table">
                  {cols.length > 0 && (
                    <thead>
                      <tr>
                        {cols.map((col, ci) => (
                          <th key={ci}>{col || `Col ${ci + 1}`}</th>
                        ))}
                      </tr>
                    </thead>
                  )}
                  <tbody>
                    {previewRows.map((row, ri) => (
                      <tr key={ri}>
                        {(Array.isArray(row) ? row : []).map((cell, ci) => (
                          <td key={ci}>{cell}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {rows.length > 10 && (
                <div className="pdf-table-footer">
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setExpanded((prev) => ({ ...prev, [idx]: !prev[idx] }))}
                  >
                    {isExp ? 'Show fewer rows' : `Show all ${rows.length} rows (+${rows.length - 10} more)`}
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SparklineSvg({ points, up }) {
  if (!Array.isArray(points) || points.length < 2) return null;
  const w = 128;
  const h = 38;
  const min = Math.min(...points);
  const max = Math.max(...points);
  const span = max - min || 1;
  const coords = points
    .map((v, idx) => {
      const x = (idx / (points.length - 1)) * (w - 6) + 3;
      const y = h - 4 - ((v - min) / span) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-label="5-day price sparkline">
      <polyline
        fill="none"
        stroke={up ? '#0d6b58' : '#b42318'}
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords}
      />
    </svg>
  );
}

function InstantCardView({ card }) {
  if (!card) return null;
  if (card.type === 'weather') {
    return (
      <div className="instant-card" aria-label="Live weather forecast">
        <div className="weather-main">
          <div>
            <div className="instant-card-label">
              <CloudSun size={13} />
              Live Weather · {card.source || 'Open-Meteo'}
            </div>
            <div className="weather-now">
              <span className="weather-emoji" aria-hidden="true">{card.icon || '🌤️'}</span>
              <div>
                <div className="instant-big-val">{card.temperature_c}°C</div>
                <div style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--ink-primary)' }}>
                  {card.location} · <span style={{ color: 'var(--ink-secondary)', fontWeight: 500 }}>{card.condition}</span>
                </div>
              </div>
            </div>
          </div>
          <div className="weather-metrics">
            <span>Feels like <strong>{card.feels_like_c}°C</strong></span>
            <span>Humidity <strong>{card.humidity}%</strong></span>
            <span>Wind <strong>{card.wind_kmh} km/h</strong></span>
          </div>
        </div>
        {card.forecast?.length > 0 && (
          <div className="weather-forecast-grid">
            {card.forecast.map((d) => (
              <div key={d.date} className="weather-day">
                <div className="weather-day-date">{d.date.slice(5)}</div>
                <div style={{ fontSize: 20 }}>{d.icon}</div>
                <div className="weather-day-temps">
                  {d.temp_max != null ? `${Math.round(d.temp_max)}°` : '—'} / {d.temp_min != null ? `${Math.round(d.temp_min)}°` : '—'}
                </div>
                {d.rain_prob != null && (
                  <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>💧 {d.rain_prob}%</div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }
  if (card.type === 'translate') {
    return (
      <div className="instant-card" aria-label="Instant translation">
        <div className="instant-card-label">
          <Languages size={13} />
          {card.title}
        </div>
        <div className="translate-grid">
          <div className="translate-pane">
            <div className="translate-lang">{card.source_lang}</div>
            <div className="translate-text" style={{ fontWeight: 500 }}>{card.source_text}</div>
          </div>
          <ArrowRightLeft size={16} style={{ color: 'var(--ink-muted)', justifySelf: 'center' }} />
          <div className="translate-pane" style={{ borderColor: '#b9ddd4', background: '#f5fbf9' }}>
            <div className="translate-lang">{card.target_lang}</div>
            <div className="translate-text">{card.translated_text}</div>
          </div>
        </div>
        {card.alternatives?.length > 0 && (
          <div className="instant-sub">
            Alternatives: {card.alternatives.join(' · ')} · Source: {card.source}
          </div>
        )}
      </div>
    );
  }
  if (card.type === 'dictionary') {
    return (
      <div className="instant-card" aria-label="Dictionary definition">
        <div className="instant-card-head">
          <div>
            <div className="instant-card-label">
              <BookOpen size={13} />
              {card.source || 'Dictionary'} ({card.lang || 'EN'})
            </div>
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, flexWrap: 'wrap' }}>
              <span className="instant-big-val" style={{ fontSize: 24 }}>{card.word}</span>
              {card.phonetic && (
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 13.5, color: 'var(--ink-muted)' }}>
                  {card.phonetic}
                </span>
              )}
            </div>
          </div>
          {card.source_url && (
            <a href={card.source_url} target="_blank" rel="noopener noreferrer" style={{ fontSize: 12 }}>
              Wiktionary <ExternalLink size={11} style={{ verticalAlign: '-1px' }} />
            </a>
          )}
        </div>
        {(card.meanings || []).map((m, i) => (
          <div key={i} className="dict-meaning">
            <div className="dict-pos">{m.part_of_speech}</div>
            <ol className="dict-def-list">
              {(m.definitions || []).map((d, j) => (
                <li key={j}>
                  <div>{d.definition}</div>
                  {d.example && <div className="dict-example">“{d.example}”</div>}
                </li>
              ))}
            </ol>
            {m.synonyms?.length > 0 && (
              <div className="instant-sub" style={{ marginTop: 4 }}>
                Synonyms: <strong>{m.synonyms.join(', ')}</strong>
              </div>
            )}
          </div>
        ))}
      </div>
    );
  }
  if (card.type === 'finance') {
    const up = (card.change || 0) >= 0;
    return (
      <div className="instant-card" aria-label="Live finance quote">
        <div className="instant-card-head">
          <div>
            <div className="instant-card-label">
              <TrendingUp size={13} />
              Live Market Quote · {card.exchange || card.symbol}
            </div>
            <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 4 }}>
              {card.name} <span style={{ color: 'var(--ink-muted)', fontFamily: 'var(--font-mono)', fontSize: 13 }}>({card.symbol})</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, flexWrap: 'wrap' }}>
              <span className="instant-big-val">
                {card.formatted_price}{' '}
                <span style={{ fontSize: 15, fontWeight: 500, color: 'var(--ink-muted)' }}>{card.currency}</span>
              </span>
              <span className={up ? 'finance-delta-up' : 'finance-delta-down'}>
                {up ? '+' : ''}{card.change} ({up ? '+' : ''}{card.change_percent}%)
              </span>
            </div>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 6 }}>
            <SparklineSvg points={card.sparkline} up={up} />
            {card.source_url && (
              <a href={card.source_url} target="_blank" rel="noopener noreferrer" style={{ fontSize: 12 }}>
                Yahoo Finance <ExternalLink size={11} style={{ verticalAlign: '-1px' }} />
              </a>
            )}
          </div>
        </div>
        <div className="finance-stats-grid">
          <span>Prev Close: <strong>{card.previous_close}</strong></span>
          {card.day_low != null && card.day_high != null && (
            <span>Day Range: <strong>{card.day_low} – {card.day_high}</strong></span>
          )}
          {card.fifty_two_week_low != null && card.fifty_two_week_high != null && (
            <span>52W Range: <strong>{card.fifty_two_week_low} – {card.fifty_two_week_high}</strong></span>
          )}
          {card.market_state && <span>Status: <strong>{card.market_state}</strong></span>}
        </div>
      </div>
    );
  }
  if (card.type === 'currency') {
    return (
      <div className="instant-card" aria-label="Real-time currency converter">
        <div className="instant-card-label">
          <ArrowRightLeft size={13} />
          {card.title}
        </div>
        <div className="instant-big-val">
          {card.formatted_from} = {card.formatted_to}
        </div>
        <div className="instant-sub">
          {card.rate_summary} · Source: {card.source}
          {card.updated_at ? ` · Updated ${card.updated_at.slice(0, 16)}` : ''}
        </div>
      </div>
    );
  }
  if (card.type === 'calculator' || card.type === 'unit_converter') {
    return (
      <div className="instant-card" aria-label="Instant calculation">
        <div className="instant-card-label">
          <Calculator size={13} />
          {card.title}
        </div>
        <div className="instant-big-val">
          {card.type === 'calculator' ? `= ${card.result}` : `${card.from_text} = ${card.to_text}`}
        </div>
        <div className="instant-sub">
          {card.type === 'calculator' ? card.expression : card.formula} · Computed locally in 0 ms
        </div>
      </div>
    );
  }
  return null;
}

function KnowledgePanelView({ panel }) {
  if (!panel || !panel.title) return null;
  return (
    <aside className="knowledge-panel" aria-label="Knowledge Panel">
      {panel.image && (
        <div className="kp-image-wrap">
          <img
            src={panel.image}
            alt={panel.title}
            loading="lazy"
            referrerPolicy="no-referrer"
            onError={(ev) => {
              ev.currentTarget.closest('.kp-image-wrap').style.display = 'none';
            }}
          />
        </div>
      )}
      <div className="kp-body">
        <h3 className="kp-title">{panel.title}</h3>
        {panel.subtitle && <div className="kp-subtitle">{panel.subtitle}</div>}
        <p className="kp-summary">{panel.summary}</p>
        {panel.facts?.length > 0 && (
          <div className="kp-facts">
            {panel.facts.map((f) => (
              <div key={f.label} className="kp-fact-row">
                <span className="kp-fact-label">{f.label}</span>
                <span className="kp-fact-value">{f.value}</span>
              </div>
            ))}
          </div>
        )}
        {panel.source_url && (
          <a href={panel.source_url} target="_blank" rel="noopener noreferrer" style={{ fontSize: 12.5, fontWeight: 500 }}>
            Read on {panel.source || 'Wikipedia'} <ExternalLink size={12} style={{ verticalAlign: '-1px' }} />
          </a>
        )}
      </div>
    </aside>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState('resolve');
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem('scout_theme');
      if (saved === 'dark' || saved === 'light') return saved;
      if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
        return 'dark';
      }
    } catch {
      // ignore storage errors
    }
    return 'light';
  });
  const [user, setUser] = useState(null);
  const [authNotice, setAuthNotice] = useState(null);
  const [needsStandaloneLink, setNeedsStandaloneLink] = useState(false);
  const [health, setHealth] = useState(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [savedItems, setSavedItems] = useState([]);
  const [toast, setToast] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [highlightedSource, setHighlightedSource] = useState(null);

  // Search state (+ v7.0 live autocomplete & follow-up threads)
  const [searchQuery, setSearchQuery] = useState('NVDA stock price');
  const [searchTopic, setSearchTopic] = useState('auto');
  const [searchTimeRange, setSearchTimeRange] = useState('any');
  const [searchCountry, setSearchCountry] = useState('auto');
  const [searchDepth, setSearchDepth] = useState('basic');
  const [includeImages, setIncludeImages] = useState(true);
  const [rerankPassages, setRerankPassages] = useState(false);
  const [includeAnswer, setIncludeAnswer] = useState(true);
  const [bypassCache, setBypassCache] = useState(false);
  const [includeDomainsText, setIncludeDomainsText] = useState('');
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchData, setSearchData] = useState(null);
  const [searchError, setSearchError] = useState(null);
  const [showRawSearch, setShowRawSearch] = useState(false);
  const [expandedContentIdx, setExpandedContentIdx] = useState(null);
  const [domainFeedbackMap, setDomainFeedbackMap] = useState({});
  const [searchVertical, setSearchVertical] = useState('all'); // 'all' | 'images' | 'videos' | 'news'
  const [lightboxIdx, setLightboxIdx] = useState(null);
  const [playingVideoId, setPlayingVideoId] = useState(null);
  const [expandedClusters, setExpandedClusters] = useState({});
  const [suggestions, setSuggestions] = useState([]);
  const [suggestSource, setSuggestSource] = useState('');
  const [suggestOpen, setSuggestOpen] = useState(false);
  const [suggestIdx, setSuggestIdx] = useState(-1);
  const suggestWrapRef = useRef(null);
  const [searchHistory, setSearchHistory] = useState([]);
  const [searchFollowupInput, setSearchFollowupInput] = useState('');

  // Deep Research state (Perplexity-style SSE streaming + rich Markdown + follow-up threads)
  const [researchQuery, setResearchQuery] = useState('FastAPI vs Flask performance 2026');
  const [researchDepth, setResearchDepth] = useState('standard');
  const [researchCountry, setResearchCountry] = useState('auto');
  const [showByok, setShowByok] = useState(false);
  const [byokProvider, setByokProvider] = useState('gemini');
  const [byokApiKey, setByokApiKey] = useState('');
  const [byokModel, setByokModel] = useState('');
  const [byokBaseUrl, setByokBaseUrl] = useState('');
  const [researchLoading, setResearchLoading] = useState(false);
  const [researchData, setResearchData] = useState(null);
  const [researchError, setResearchError] = useState(null);
  const [researchViewRaw, setResearchViewRaw] = useState(false);
  const [researchHistory, setResearchHistory] = useState([]);
  const [researchFollowupInput, setResearchFollowupInput] = useState('');
  const [streamStage, setStreamStage] = useState('');
  const [streamProgress, setStreamProgress] = useState(0);
  const [streamSubqueries, setStreamSubqueries] = useState([]);
  const [streamSources, setStreamSources] = useState([]);
  const [streamReport, setStreamReport] = useState('');

  // Extract state (+ JSON Schema & External Camoufox Worker Connector)
  const [extractInput, setExtractInput] = useState('https://arxiv.org/pdf/1706.03762');
  const [extractMode, setExtractMode] = useState('fast');
  const [extractLoading, setExtractLoading] = useState(false);
  const [extractData, setExtractData] = useState(null);
  const [extractError, setExtractError] = useState(null);
  const [extractFormat, setExtractFormat] = useState('rendered'); // 'rendered' | 'markdown' | 'text'
  const [showExtractSchema, setShowExtractSchema] = useState(false);
  const [extractSchemaText, setExtractSchemaText] = useState(SCHEMA_PRESETS[0].schema);
  const [extractPromptText, setExtractPromptText] = useState('');
  const [showWorkerConfig, setShowWorkerConfig] = useState(false);
  const [camoufoxWorkerUrl, setCamoufoxWorkerUrl] = useState('');
  const [camoufoxWorkerKey, setCamoufoxWorkerKey] = useState('');
  const [workerTesting, setWorkerTesting] = useState(false);
  const [workerTestResult, setWorkerTestResult] = useState(null);

  // Batch & CSV (Exa Websets-style multi-site table & multi-query batch)
  const [batchMode, setBatchMode] = useState('webset'); // 'webset' | 'queries'
  const [batchInputSource, setBatchInputSource] = useState('query'); // 'query' | 'urls'
  const [batchQuery, setBatchQuery] = useState(BATCH_WEBSET_PRESETS[1].query);
  const [batchUrlsText, setBatchUrlsText] = useState(BATCH_WEBSET_PRESETS[0].urls);
  const [batchSchemaText, setBatchSchemaText] = useState(BATCH_WEBSET_PRESETS[1].schema);
  const [batchQueriesText, setBatchQueriesText] = useState(
    'NVDA stock price\n100 USD to IDR\nCuaca Jakarta hari ini\nFastAPI vs Litestar benchmark'
  );
  const [batchLimit, setBatchLimit] = useState(5);
  const [batchScrapeMode, setBatchScrapeMode] = useState('fast');
  const [batchCountry, setBatchCountry] = useState('auto');
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchData, setBatchData] = useState(null);
  const [batchError, setBatchError] = useState(null);

  // Crawl & Map state
  const [crawlUrl, setCrawlUrl] = useState('https://en.wikipedia.org/wiki/Information_retrieval');
  const [crawlInstructions, setCrawlInstructions] = useState('ranking models and search evaluation');
  const [crawlAction, setCrawlAction] = useState('crawl'); // 'crawl' | 'map'
  const [crawlEngineMode, setCrawlEngineMode] = useState('fast'); // 'fast' | 'camoufox'
  const [crawlIncludePdfs, setCrawlIncludePdfs] = useState(false);
  const [crawlLimit, setCrawlLimit] = useState(4);
  const [mapLimit, setMapLimit] = useState(25);
  const [crawlLoading, setCrawlLoading] = useState(false);
  const [crawlData, setCrawlData] = useState(null);
  const [mapData, setMapData] = useState(null);
  const [crawlError, setCrawlError] = useState(null);
  const [expandedCrawlIdx, setExpandedCrawlIdx] = useState(0);

  // Similar state
  const [similarUrl, setSimilarUrl] = useState('https://en.wikipedia.org/wiki/High-speed_rail_in_Indonesia');
  const [excludeSameDomain, setExcludeSameDomain] = useState(true);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [similarData, setSimilarData] = useState(null);
  const [similarError, setSimilarError] = useState(null);

  // Benchmarks & Live Engine Circuit Telemetry state
  const [benchSuite, setBenchSuite] = useState('full');
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchReport, setBenchReport] = useState(null);
  const [benchHistory, setBenchHistory] = useState([]);
  const [benchComparisons, setBenchComparisons] = useState([]);
  const [benchError, setBenchError] = useState(null);
  const [telemetry, setTelemetry] = useState(null);
  const [telemetryLoading, setTelemetryLoading] = useState(false);
  const [resettingCircuits, setResettingCircuits] = useState(false);

  // API keys state
  const [apiKeys, setApiKeys] = useState([]);
  const [newKeyName, setNewKeyName] = useState('');
  const [createdRawKey, setCreatedRawKey] = useState(null);
  const [keysLoading, setKeysLoading] = useState(false);
  const [keysError, setKeysError] = useState(null);
  const [codeLang, setCodeLang] = useState('curl');

  const showToast = useCallback((msg) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3200);
  }, []);

  const copyText = useCallback(async (text, id) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1800);
    } catch {
      showToast('Unable to copy to clipboard');
    }
  }, [showToast]);

  const scrollToCitation = useCallback((prefix, refNum) => {
    const key = `${prefix}-${refNum}`;
    const el = document.getElementById(`${prefix}-source-${refNum}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      setHighlightedSource(key);
      setTimeout(() => setHighlightedSource((cur) => (cur === key ? null : cur)), 2200);
    }
  }, []);

  const downloadFile = useCallback((content, filename, mimeType) => {
    const blob = new Blob([content || ''], { type: mimeType });
    const dl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = dl;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(dl);
  }, []);

  const fetchTelemetry = useCallback(async () => {
    setTelemetryLoading(true);
    try {
      const res = await fetch('/api/telemetry');
      if (res.ok) {
        const data = await res.json();
        setTelemetry(data);
      }
    } catch {
      // ignore non-critical telemetry fetch errors
    } finally {
      setTelemetryLoading(false);
    }
  }, []);

  const handleResetCircuits = useCallback(async () => {
    setResettingCircuits(true);
    try {
      const res = await fetch('/api/telemetry/reset-circuits', { method: 'POST' });
      if (res.ok) {
        showToast('All engine circuit breakers reset');
        await fetchTelemetry();
      }
    } catch {
      showToast('Could not reset circuits');
    } finally {
      setResettingCircuits(false);
    }
  }, [fetchTelemetry, showToast]);

  // Dark / Light theme sync
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem('scout_theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  // Global keyboard shortcuts: '/' focuses Search bar, 'Escape' closes overlays
  useEffect(() => {
    const onKeyDown = (ev) => {
      if (ev.key === 'Escape') {
        setLightboxIdx(null);
        setDrawerOpen(false);
        setSuggestOpen(false);
        return;
      }
      if (ev.key === '/' && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        const tag = (ev.target?.tagName || '').toLowerCase();
        if (tag === 'input' || tag === 'textarea' || tag === 'select' || ev.target?.isContentEditable) {
          return;
        }
        ev.preventDefault();
        setActiveTab('search');
        setTimeout(() => {
          const inp = document.getElementById('input-search-query');
          if (inp) {
            inp.focus();
            inp.select();
          }
        }, 20);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Debounced live autocomplete suggestions (GET /api/suggest)
  useEffect(() => {
    const q = searchQuery.trim();
    if (!suggestOpen || q.length < 2 || q.endsWith(':') || q.endsWith('"')) {
      setSuggestions([]);
      setSuggestIdx(-1);
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(
          `/api/suggest?q=${encodeURIComponent(q)}&country=${encodeURIComponent(searchCountry)}&limit=7`,
          { signal: ctrl.signal }
        );
        if (!res.ok) return;
        const data = await res.json();
        setSuggestions(Array.isArray(data.suggestions) ? data.suggestions : []);
        setSuggestSource(data.source || '');
        setSuggestIdx(-1);
      } catch {
        // aborted or network error
      }
    }, 160);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [searchQuery, searchCountry, suggestOpen]);

  // Close autocomplete menu when clicking outside
  useEffect(() => {
    const onOutside = (ev) => {
      if (suggestWrapRef.current && !suggestWrapRef.current.contains(ev.target)) {
        setSuggestOpen(false);
      }
    };
    document.addEventListener('mousedown', onOutside);
    return () => document.removeEventListener('mousedown', onOutside);
  }, []);

  // Auto-refresh telemetry when opening Benchmarks tab
  useEffect(() => {
    if (activeTab === 'benchmarks') {
      fetchTelemetry();
    }
  }, [activeTab, fetchTelemetry]);

  // Health + benchmark history on mount
  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((d) => setHealth(d))
      .catch(() => {});

    fetch('/api/benchmarks')
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.runs)) {
          setBenchHistory(d.runs);
          if (d.runs.length > 0) setBenchReport((prev) => prev || d.runs[0]);
        }
        if (Array.isArray(d.comparisons)) setBenchComparisons(d.comparisons);
      })
      .catch(() => {});
  }, []);

  // Auth listener + strictly gated user-owned Firestore subscription
  useEffect(() => {
    let unsubSaved = null;
    const unsubAuth = onAuthStateChanged(auth, (currentUser) => {
      setUser(currentUser);
      if (unsubSaved) {
        unsubSaved();
        unsubSaved = null;
      }
      if (!currentUser) {
        setSavedItems([]);
        setApiKeys([]);
        return;
      }

      const q = fsQuery(collection(db, 'savedSearches'), where('ownerId', '==', currentUser.uid));
      unsubSaved = onSnapshot(
        q,
        (snap) => {
          const items = snap.docs
            .map((d) => ({ id: d.id, ...d.data() }))
            .sort((a, b) => (b.createdAt || '').localeCompare(a.createdAt || ''));
          setSavedItems(items);
        },
        (err) => {
          try {
            handleFirestoreError(err, OperationType.LIST, 'savedSearches');
          } catch {
            setAuthNotice('Could not load saved queries due to permissions.');
          }
        }
      );

      // Load user API keys via verified ID token
      currentUser
        .getIdToken()
        .then((token) =>
          fetch('/api/keys', { headers: { Authorization: `Bearer ${token}` } }).then((r) =>
            r.ok ? r.json() : { keys: [] }
          )
        )
        .then((d) => setApiKeys(d.keys || []))
        .catch(() => {});
    });

    return () => {
      if (unsubSaved) unsubSaved();
      unsubAuth();
    };
  }, []);

  const ensureSignedIn = useCallback(async () => {
    if (auth.currentUser) return auth.currentUser;
    if (isEmbeddedPreview()) {
      setNeedsStandaloneLink(true);
      setAuthNotice('Sign-in popups are blocked inside embedded previews. Open in a browser tab to sign in.');
      return null;
    }
    try {
      setAuthNotice(null);
      setNeedsStandaloneLink(false);
      const signedIn = await signInWithGoogle();
      return signedIn;
    } catch (err) {
      const code = err?.code || '';
      if (
        code === 'auth/popup-blocked' ||
        code === 'auth/popup-closed-by-user' ||
        code === 'auth/cancelled-popup-request' ||
        code === 'auth/unauthorized-domain'
      ) {
        setNeedsStandaloneLink(true);
      }
      setAuthNotice(err?.message || 'Sign-in could not be completed.');
      return null;
    }
  }, []);

  const handleSaveItem = useCallback(
    async ({ tool, title, queryText, optionsObj, resultCount, latencyMs, topSummary }) => {
      const activeUser = await ensureSignedIn();
      if (!activeUser) return;
      const payload = {
        ownerId: activeUser.uid,
        title: String(title || queryText).slice(0, 140),
        tool,
        query: String(queryText).slice(0, 600),
        optionsJson: JSON.stringify(optionsObj || {}).slice(0, 2000),
        resultCount: Math.max(0, Math.min(100, Number(resultCount) || 0)),
        latencyMs: Math.max(0, Math.min(600000, Number(latencyMs) || 0)),
        topSummary: String(topSummary || '').slice(0, 1000),
        createdAt: new Date().toISOString(),
      };
      try {
        await addDoc(collection(db, 'savedSearches'), payload);
        showToast('Saved to your library');
      } catch (err) {
        try {
          handleFirestoreError(err, OperationType.CREATE, 'savedSearches');
        } catch {
          setAuthNotice('Unable to save item. Please verify you are signed in.');
        }
      }
    },
    [ensureSignedIn, showToast]
  );

  const handleDeleteSaved = useCallback(async (id) => {
    try {
      await deleteDoc(doc(db, 'savedSearches', id));
      showToast('Removed saved entry');
    } catch (err) {
      try {
        handleFirestoreError(err, OperationType.DELETE, `savedSearches/${id}`);
      } catch {
        setAuthNotice('Could not delete saved entry.');
      }
    }
  }, [showToast]);

  // Mini-Navboost feedback handler
  const sendDomainFeedback = useCallback(
    async (domain, action, silent = false) => {
      if (!domain) return;
      try {
        const res = await fetch('/api/feedback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ domain, action }),
        });
        if (!res.ok) return;
        const data = await res.json();
        setDomainFeedbackMap((prev) => ({ ...prev, [domain]: data.signal }));
        if (!silent) {
          if (action === 'boost') {
            showToast(`Boosted ${domain} for future rankings`);
          } else if (action === 'block') {
            showToast(`Blocked ${domain} from search results`);
            setSearchData((prev) =>
              prev
                ? {
                    ...prev,
                    results: (prev.results || []).filter((item) => item.domain !== domain),
                    result_count: (prev.results || []).filter((item) => item.domain !== domain).length,
                  }
                : prev
            );
          } else if (action === 'reset') {
            showToast(`Reset preference for ${domain}`);
          }
        }
      } catch {
        // Non-blocking feedback
      }
    },
    [showToast]
  );

  const insertOperator = (snippet) => {
    setSearchQuery((prev) => {
      const trimmed = prev.trim();
      if (!trimmed) return snippet;
      return `${trimmed} ${snippet}`;
    });
    setSuggestOpen(false);
    setTimeout(() => {
      const inp = document.getElementById('input-search-query');
      if (inp) inp.focus();
    }, 10);
  };

  // Execute Search (+ follow-up thread context)
  const runSearch = async (e, overrideQuery, overrideOpts) => {
    if (e) e.preventDefault();
    const q = (overrideQuery ?? searchQuery).trim();
    if (!q) return;
    const effTopic = overrideOpts?.topic ?? searchTopic;
    const isFollowup = Boolean(overrideOpts?.isFollowup);
    const activeHistory = isFollowup ? searchHistory.slice(-4) : [];
    setSuggestOpen(false);
    setSearchLoading(true);
    setSearchError(null);
    setExpandedContentIdx(null);
    setLightboxIdx(null);
    setPlayingVideoId(null);
    setExpandedClusters({});
    if (overrideOpts?.vertical) {
      setSearchVertical(overrideOpts.vertical);
    }
    try {
      const include_domains = includeDomainsText
        .split(',')
        .map((d) => d.trim())
        .filter(Boolean);
      const payload = {
        query: q,
        topic: effTopic,
        time_range: searchTimeRange,
        country: searchCountry,
        search_depth: searchDepth,
        include_images: includeImages,
        include_content: searchDepth === 'advanced',
        rerank_passages: rerankPassages || searchDepth === 'advanced',
        include_answer: includeAnswer,
        use_cache: !bypassCache,
        max_results: 10,
        include_domains,
      };
      if (activeHistory.length > 0) {
        payload.history = activeHistory;
      }
      const res = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Search failed');
      setSearchData(data);
      setSearchQuery(q);
      setSearchHistory((prev) => (isFollowup ? [...prev.slice(-5), q] : [q]));
      setSearchFollowupInput('');
    } catch (err) {
      setSearchError(err.message);
    } finally {
      setSearchLoading(false);
    }
  };

  // Execute Deep Research with Perplexity-style live SSE streaming (+ follow-up thread context)
  const runResearch = async (e, overrideQuery, overrideOpts) => {
    if (e) e.preventDefault();
    const q = (overrideQuery ?? researchQuery).trim();
    if (!q) return;
    const isFollowup = Boolean(overrideOpts?.isFollowup);
    const activeHistory = isFollowup ? researchHistory.slice(-4) : [];
    setResearchLoading(true);
    setResearchError(null);
    setResearchData(null);
    setStreamStage('Connecting to Deep Research stream...');
    setStreamProgress(4);
    setStreamSubqueries([]);
    setStreamSources([]);
    setStreamReport('');
    try {
      const payload = {
        query: q,
        depth: researchDepth,
        country: researchCountry,
        max_sources: researchDepth === 'deep' ? 10 : 6,
      };
      if (activeHistory.length > 0) {
        payload.history = activeHistory;
      }
      if (showByok && byokApiKey.trim()) {
        payload.llm_api_key = byokApiKey.trim();
        payload.llm_provider = byokProvider;
        if (byokModel.trim()) payload.llm_model = byokModel.trim();
        if (byokBaseUrl.trim()) payload.llm_base_url = byokBaseUrl.trim();
      }
      const res = await fetch('/api/research/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || errData.error || 'Deep research failed');
      }
      if (!res.body || typeof res.body.getReader !== 'function') {
        const fallback = await fetch('/api/research', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await fallback.json();
        if (!fallback.ok) throw new Error(data.detail || data.error || 'Deep research failed');
        setResearchData(data);
        setResearchQuery(q);
        setResearchHistory((prev) => (isFollowup ? [...prev.slice(-5), q] : [q]));
        setResearchFollowupInput('');
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let gotDone = false;

      const processBlock = (block) => {
        const lines = block.split('\n');
        let evType = 'message';
        const dataLines = [];
        for (const ln of lines) {
          if (ln.startsWith('event:')) evType = ln.slice(6).trim();
          else if (ln.startsWith('data:')) dataLines.push(ln.slice(5).trim());
        }
        if (!dataLines.length) return;
        let parsed = null;
        try {
          parsed = JSON.parse(dataLines.join('\n'));
        } catch {
          return;
        }
        if (evType === 'stage') {
          if (parsed.message) setStreamStage(parsed.message);
          if (typeof parsed.progress === 'number') setStreamProgress(parsed.progress);
        } else if (evType === 'subquery_done') {
          setStreamSubqueries((prev) => [...prev, parsed]);
          if (typeof parsed.progress === 'number') setStreamProgress(parsed.progress);
        } else if (evType === 'source_read') {
          setStreamSources((prev) => {
            if (prev.some((s) => s.url === parsed.url)) return prev;
            return [...prev, parsed];
          });
          if (typeof parsed.progress === 'number') setStreamProgress(parsed.progress);
        } else if (evType === 'chunk') {
          if (parsed.delta) setStreamReport((prev) => prev + parsed.delta);
        } else if (evType === 'done') {
          gotDone = true;
          setStreamProgress(100);
          setResearchData(parsed);
        } else if (evType === 'error') {
          throw new Error(parsed.error || 'Deep research stream error');
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\n\n');
        buffer = parts.pop() || '';
        for (const block of parts) {
          if (block.trim()) processBlock(block);
        }
      }
      if (buffer.trim()) processBlock(buffer);
      if (!gotDone) {
        throw new Error('Research stream closed unexpectedly before completion');
      }
      setResearchQuery(q);
      setResearchHistory((prev) => (isFollowup ? [...prev.slice(-5), q] : [q]));
      setResearchFollowupInput('');
    } catch (err) {
      setResearchError(err.message);
    } finally {
      setResearchLoading(false);
    }
  };

  // Test optional external Camoufox Worker connection
  const testCamoufoxWorker = async () => {
    setWorkerTesting(true);
    setWorkerTestResult(null);
    try {
      const res = await fetch('/api/camoufox/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          worker_url: camoufoxWorkerUrl.trim(),
          worker_key: camoufoxWorkerKey.trim(),
        }),
      });
      const data = await res.json();
      setWorkerTestResult(data);
    } catch (err) {
      setWorkerTestResult({ ok: false, connected: false, error: err.message });
    } finally {
      setWorkerTesting(false);
    }
  };

  // Execute Extract (+ optional JSON Schema & External Camoufox Worker)
  const runExtract = async (e, overrideMode, overrideUrl) => {
    if (e) e.preventDefault();
    const rawSource = typeof overrideUrl === 'string' && overrideUrl.trim() ? overrideUrl : extractInput;
    const urls = rawSource
      .split(/[\n,]+/)
      .map((u) => u.trim())
      .filter(Boolean);
    if (!urls.length) return;
    const activeMode = overrideMode || extractMode;
    setExtractLoading(true);
    setExtractError(null);
    try {
      const body = { urls, max_chars: 20000, mode: activeMode };
      if (showExtractSchema && extractSchemaText.trim()) {
        try {
          body.schema = JSON.parse(extractSchemaText);
        } catch {
          throw new Error('Invalid JSON in Schema field. Please provide a valid JSON object.');
        }
        if (extractPromptText.trim()) body.prompt = extractPromptText.trim();
      }
      if (activeMode === 'camoufox' && camoufoxWorkerUrl.trim()) {
        body.worker_url = camoufoxWorkerUrl.trim();
        if (camoufoxWorkerKey.trim()) body.worker_key = camoufoxWorkerKey.trim();
      }
      const res = await fetch('/api/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Extraction failed');
      setExtractData(data);
    } catch (err) {
      setExtractError(err.message);
    } finally {
      setExtractLoading(false);
    }
  };

  const openAndExtractUrl = (targetUrl) => {
    if (!targetUrl) return;
    setExtractInput(targetUrl);
    setActiveTab('extract');
    runExtract(null, 'fast', targetUrl);
  };

  // Execute Exa Websets-Style Batch Research & CSV Table Export (POST /api/batch)
  const runBatch = async (e) => {
    if (e) e.preventDefault();
    setBatchLoading(true);
    setBatchError(null);
    try {
      const body = {
        mode: batchMode,
        country: batchCountry,
        limit: Number(batchLimit) || 5,
      };
      if (batchMode === 'queries') {
        const queries = batchQueriesText
          .split('\n')
          .map((q) => q.trim())
          .filter(Boolean);
        if (!queries.length) throw new Error('Enter at least one search query (one per line).');
        body.queries = queries.slice(0, 8);
      } else {
        body.scrape_mode = batchScrapeMode;
        if (batchInputSource === 'urls') {
          const urls = batchUrlsText
            .split(/[\n,]+/)
            .map((u) => u.trim())
            .filter(Boolean);
          if (!urls.length) throw new Error('Enter at least one public URL.');
          body.urls = urls.slice(0, 8);
        } else {
          if (!batchQuery.trim()) throw new Error('Enter a discovery query for the Webset table.');
          body.query = batchQuery.trim();
        }
        if (batchSchemaText.trim()) {
          try {
            body.schema = JSON.parse(batchSchemaText);
          } catch {
            throw new Error('Invalid JSON in Webset Schema field.');
          }
        }
      }
      const res = await fetch('/api/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Batch workflow failed');
      setBatchData(data);
    } catch (err) {
      setBatchError(err.message);
    } finally {
      setBatchLoading(false);
    }
  };

  // Execute Site Crawl or Map
  const runCrawlOrMap = async (e, overrideOpts) => {
    if (e) e.preventDefault();
    const targetUrl = (overrideOpts?.url ?? crawlUrl).trim();
    const activeAction = overrideOpts?.action ?? crawlAction;
    const instr = (overrideOpts?.instructions ?? crawlInstructions).trim();
    if (!targetUrl) return;
    setCrawlLoading(true);
    setCrawlError(null);
    setExpandedCrawlIdx(0);
    try {
      const endpoint = activeAction === 'map' ? '/api/map' : '/api/crawl';
      const body =
        activeAction === 'map'
          ? {
              url: targetUrl,
              instructions: instr,
              limit: Number(mapLimit) || 25,
              max_depth: 2,
              include_pdfs: crawlIncludePdfs,
            }
          : {
              url: targetUrl,
              instructions: instr,
              limit: Number(crawlLimit) || 4,
              max_depth: 2,
              mode: crawlEngineMode,
              include_pdfs: crawlIncludePdfs,
              max_chars_per_page: 10000,
            };
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || `${activeAction} failed`);
      if (activeAction === 'map') {
        setMapData(data);
        setCrawlData(null);
      } else {
        setCrawlData(data);
        setMapData(null);
      }
    } catch (err) {
      setCrawlError(err.message);
    } finally {
      setCrawlLoading(false);
    }
  };

  // Execute Find Similar
  const runSimilar = async (e) => {
    if (e) e.preventDefault();
    if (!similarUrl.trim()) return;
    setSimilarLoading(true);
    setSimilarError(null);
    try {
      const res = await fetch('/api/similar', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: similarUrl.trim(),
          max_results: 8,
          exclude_source_domain: excludeSameDomain,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Similarity search failed');
      setSimilarData(data);
    } catch (err) {
      setSimilarError(err.message);
    } finally {
      setSimilarLoading(false);
    }
  };

  // Execute Live Benchmark
  const runBenchmark = async (suiteOverride) => {
    const suite = suiteOverride || benchSuite;
    setBenchSuite(suite);
    setBenchLoading(true);
    setBenchError(null);
    try {
      const res = await fetch('/api/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ suite }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Benchmark run failed');
      setBenchReport(data);
      if (Array.isArray(data.comparisons)) setBenchComparisons(data.comparisons);
      setBenchHistory((prev) => [data, ...prev.filter((r) => r.runId !== data.runId)].slice(0, 15));
      showToast(`Benchmark completed (${data.summary?.success_rate_pct ?? 0}% pass)`);
    } catch (err) {
      setBenchError(err.message);
    } finally {
      setBenchLoading(false);
    }
  };

  // API Key creation & revocation
  const handleCreateKey = async (e) => {
    e.preventDefault();
    const label = newKeyName.trim();
    if (!label) return;
    const activeUser = await ensureSignedIn();
    if (!activeUser) return;
    setKeysLoading(true);
    setKeysError(null);
    setCreatedRawKey(null);
    try {
      const token = await activeUser.getIdToken();
      const res = await fetch('/api/keys', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ name: label }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || data.error || 'Could not create key');
      setCreatedRawKey(data.rawKey);
      setNewKeyName('');
      setApiKeys((prev) => [
        {
          id: data.id,
          name: data.name,
          keyPrefix: data.keyPrefix,
          requestCount: 0,
          createdAt: data.createdAt,
        },
        ...prev,
      ]);
      showToast('API key created');
    } catch (err) {
      setKeysError(err.message);
    } finally {
      setKeysLoading(false);
    }
  };

  const handleRevokeKey = async (id) => {
    if (!auth.currentUser) return;
    try {
      const token = await auth.currentUser.getIdToken();
      const res = await fetch(`/api/keys/${id}`, {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!res.ok) throw new Error('Failed to revoke key');
      setApiKeys((prev) => prev.filter((k) => k.id !== id));
      showToast('API key revoked');
    } catch (err) {
      setKeysError(err.message);
    }
  };

  const replaySaved = (item) => {
    setDrawerOpen(false);
    if (item.tool === 'search') {
      setActiveTab('search');
      setSearchQuery(item.query);
      runSearch(null, item.query);
    } else if (item.tool === 'research') {
      setActiveTab('research');
      setResearchQuery(item.query);
      runResearch(null, item.query);
    } else if (item.tool === 'extract') {
      setActiveTab('extract');
      setExtractInput(item.query);
    } else if (item.tool === 'crawl' || item.tool === 'map') {
      setActiveTab('crawl');
      setCrawlUrl(item.query);
      setCrawlAction(item.tool);
    } else if (item.tool === 'similar') {
      setActiveTab('similar');
      setSimilarUrl(item.query);
    } else {
      setActiveTab('search');
      setSearchQuery(item.query);
    }
  };

  const origin = typeof window !== 'undefined' ? window.location.origin : 'https://your-service-url';

  const snippets = useMemo(
    () => ({
      curl: `# 1. Tavily-Compatible Search + Native Operators (site:, filetype:pdf, "exact", -exclude)
curl -s -X POST "${origin}/search" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"site:arxiv.org filetype:pdf transformer","include_answer":true}'

# 2. Free TikTok & Instagram Scraping + Keyword Discovery ($0, public SSR + oEmbed)
curl -s -X POST "${origin}/social" \\
  -H "Content-Type: application/json" \\
  -d '{"urls":["https://www.tiktok.com/@tiktok/video/7106594312292453675","https://www.instagram.com/p/DLNsnpUTdVS/"]}'

# 3. Exa Websets-Style Batch Research & Structured CSV Table
curl -s -X POST "${origin}/batch" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"open source vector databases","limit":5,"schema":{"name":"string","summary":"string"}}'

# 4. Streaming Deep Research (SSE) & Live Engine Telemetry
curl -N -X POST "${origin}/research/stream" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"FastAPI vs Flask performance 2026","depth":"standard","history":["Python ASGI frameworks"]}'
curl -s "${origin}/api/telemetry"`,
      js: `// Zero-dependency TypeScript/ESM SDK (sdk/scoutsearch.ts) or native fetch
import { ScoutSearchClient } from "./sdk/scoutsearch";

const scout = new ScoutSearchClient("${origin}");

// 1. Search with operators + social topic router + C99 semantic reranker
const res = await scout.search('site:wikipedia.org "information retrieval" -spam', {
  include_answer: true,
});
console.log(res.answer, res.suggested_followups);

// 2. Free TikTok & Instagram Scraper / Discovery ($0)
const social = await scout.social({
  urls: ["https://www.tiktok.com/@tiktok/video/7106594312292453675", "https://www.instagram.com/p/DLNsnpUTdVS/"],
});
console.log(social.results.map((r) => r.social_data));

// 3. Exa Websets-Style Batch Table + RFC-4180 CSV Export
const webset = await scout.batch({
  query: "open source vector databases",
  limit: 5,
  schema: { name: "string", summary: "string", publisher: "string" },
});
console.log(webset.csv);`,
      python: `# Option A: Official tavily-python drop-in (zero code changes!)
# pip install tavily-python
from tavily import TavilyClient

client = TavilyClient(
    api_key="sk_scout_free",  # optional (or create a tracked key on the right)
    api_base_url="${origin}",
)
res = client.search("NVDA stock price", include_answer=True, include_raw_content=True)
print(res["instant_card"])

# Option B: Zero-dependency ScoutSearchClient v7.1 (sdk/scoutsearch_client.py)
from sdk.scoutsearch_client import ScoutSearchClient

scout = ScoutSearchClient("${origin}")
# Free TikTok & Instagram scraping (video/profile/post/reel) + discovery
soc = scout.social(
    urls=["https://www.tiktok.com/@tiktok/video/7106594312292453675", "https://www.instagram.com/p/DLNsnpUTdVS/"]
)
print(soc["results"][0]["social_data"])
# Batch CSV Websets & live autocomplete
webset = scout.batch(query="open source vector databases", schema={"name": "string", "summary": "string"}, limit=5)
print(webset["csv"])`,
      mcp: `{
  "mcpServers": {
    "scoutsearch": {
      "url": "${origin}/api/mcp",
      "transport": "http"
    }
  }
}

// Available MCP tools (10):
// - scout_search            (31-source search + TikTok/IG + operators + C99 semantic reranker)
// - scout_social_scrape     (Free TikTok & Instagram post/reel/profile scraper & keyword discovery)
// - scout_deep_research     (Multi-step sub-query planner + HTML/PDF + cited C99 report)
// - scout_extract           (HTML, C/C++ PDF, TikTok/IG auto-route, JSON Schema & Camoufox SPA)
// - scout_batch_extract     (Exa Websets-style multi-site table extraction + CSV export)
// - scout_map               (Discover & C-rank site URLs + optional include_pdfs)
// - scout_crawl             (Multi-page site crawler + C passage synthesis)
// - scout_find_similar      (Discover semantically related web pages)
// - scout_get_docs          (Native C MDX cleaner + mode='code' atomic snippets)
// - scout_benchmark_c_vs_py (5-workload C vs Pure Python CPU benchmark)`,
    }),
    [origin]
  );

  const maxBenchLatency = useMemo(() => {
    if (!benchReport?.cases?.length) return 1000;
    return Math.max(...benchReport.cases.map((c) => c.latency_ms || 0), 100);
  }, [benchReport]);

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <Search size={18} strokeWidth={2.3} />
            </div>
            <div>
              <span className="brand-name">ScoutSearch</span>
              <span className="brand-sub">Open General AI Search, Extract &amp; Websets</span>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Workspace modes">
            {TABS.map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  id={`tab-${t.id}`}
                  type="button"
                  className={`nav-tab ${activeTab === t.id ? 'active' : ''}`}
                  onClick={() => setActiveTab(t.id)}
                >
                  <Icon size={15} />
                  {t.label}
                </button>
              );
            })}
          </nav>

          <div className="topbar-actions">
            <button
              id="btn-theme-toggle"
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            </button>

            <button
              id="btn-saved-drawer"
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setDrawerOpen(true)}
            >
              <Bookmark size={14} />
              Saved{savedItems.length > 0 ? ` (${savedItems.length})` : ''}
            </button>

            {user ? (
              <button
                id="btn-sign-out"
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={signOutUser}
                title={user.email || 'Signed in'}
              >
                <LogOut size={14} />
                {user.displayName?.split(' ')[0] || 'Sign out'}
              </button>
            ) : (
              <button
                id="btn-sign-in"
                type="button"
                className="btn btn-primary btn-sm"
                onClick={ensureSignedIn}
              >
                <LogIn size={14} />
                Sign in with Google
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="shell">
        <div className="hero-header">
          <div>
            <h1>Free General AI Search, Deep Research &amp; Websets</h1>
            <p>
              Zero-cost self-hosted alternative to Tavily &amp; Exa — fusing 31 web, news, finance,
              social (TikTok &amp; Instagram), and academic sources with a compiled C99 core (native
              operators, 512-dim semantic reranker, PDFium extraction, and CSV Websets). Press{' '}
              <code>/</code> anytime to search.
            </p>
          </div>
          {health && (
            <div className="status-strip">
              <span className="status-dot" />
              <span>v{health.version || '8.0.0'}</span>
              <span>·</span>
              <span>{health.engines?.length || 31} sources</span>
              <span>·</span>
              <span>{health.c_core?.native_c ? 'C99 abi3 core' : 'active'}</span>
              <span>·</span>
              <span>memory {health.evidence_memory?.chunks_indexed ?? 0} chunks</span>
              <span>·</span>
              <span>cache {health.cache?.hitRate ?? 0}%</span>
            </div>
          )}
        </div>

        {authNotice && (
          <div className="alert alert-info" role="alert">
            <span>{authNotice}</span>
            <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
              {needsStandaloneLink && (
                <a
                  href={getStandaloneUrl()}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-primary btn-sm"
                >
                  Open in Browser to Sign In
                </a>
              )}
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setAuthNotice(null)}>
                Dismiss
              </button>
            </div>
          </div>
        )}

        {toast && (
          <div className="alert alert-info" role="status">
            <span>{toast}</span>
          </div>
        )}

        {/* TAB 0: UNIVERSAL RESOLVE OMNIBOX (v8.0 DEFAULT) */}
        {activeTab === 'resolve' && (
          <ResolveView
            onHealthRefresh={() =>
              fetch('/api/health')
                .then((r) => (r.ok ? r.json() : null))
                .then((d) => {
                  if (d) setHealth(d);
                })
                .catch(() => {})
            }
          />
        )}

        {/* TAB 1: WEB SEARCH */}
        {activeTab === 'search' && (
          <>
            <section className="panel">
              <form onSubmit={runSearch}>
                <div className="search-bar-row">
                  <div className="suggest-wrap" ref={suggestWrapRef}>
                    <div className="input-wrap">
                      <Search size={17} className="input-icon" />
                      <input
                        id="input-search-query"
                        type="text"
                        className="text-input with-icon"
                        autoComplete="off"
                        value={searchQuery}
                        onFocus={() => setSuggestOpen(true)}
                        onChange={(e) => {
                          setSearchQuery(e.target.value);
                          setSuggestOpen(true);
                        }}
                        onKeyDown={(e) => {
                          if (!suggestOpen || suggestions.length === 0) return;
                          if (e.key === 'ArrowDown') {
                            e.preventDefault();
                            setSuggestIdx((i) => (i + 1) % suggestions.length);
                          } else if (e.key === 'ArrowUp') {
                            e.preventDefault();
                            setSuggestIdx((i) => (i <= 0 ? suggestions.length - 1 : i - 1));
                          } else if (e.key === 'Enter' && suggestIdx >= 0 && suggestions[suggestIdx]) {
                            e.preventDefault();
                            const picked = suggestions[suggestIdx];
                            setSearchQuery(picked);
                            setSuggestOpen(false);
                            runSearch(null, picked);
                          } else if (e.key === 'Escape') {
                            setSuggestOpen(false);
                          }
                        }}
                        placeholder='Ask anything or use site:, filetype:pdf, "exact", -exclude... (press / to focus)'
                      />
                    </div>
                    {suggestOpen && suggestions.length > 0 && (
                      <div className="suggest-menu" role="listbox" aria-label="Search suggestions">
                        {suggestions.map((sug, sIdx) => (
                          <button
                            key={sug}
                            type="button"
                            role="option"
                            aria-selected={sIdx === suggestIdx}
                            className={`suggest-item ${sIdx === suggestIdx ? 'active' : ''}`}
                            onMouseDown={(ev) => {
                              ev.preventDefault();
                              setSearchQuery(sug);
                              setSuggestOpen(false);
                              runSearch(null, sug);
                            }}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                              <Search size={13} style={{ opacity: 0.6 }} />
                              {sug}
                            </span>
                            {suggestSource && (
                              <span style={{ fontSize: 10.5, color: 'var(--ink-muted)', fontFamily: 'var(--font-mono)' }}>
                                {suggestSource === 'google-suggest' ? 'suggest' : 'wiki'}
                              </span>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <button
                    id="btn-run-search"
                    type="submit"
                    className="btn btn-primary"
                    disabled={searchLoading}
                  >
                    {searchLoading ? <span className="spinner" /> : <Search size={15} />}
                    {searchLoading ? 'Searching...' : 'Search'}
                  </button>
                </div>

                <div className="controls-row">
                  <div className="pill-group" role="group" aria-label="Topic router">
                    {[
                      ['auto', 'Auto'],
                      ['general', 'General'],
                      ['social', 'Social (TT/IG)'],
                      ['news', 'News'],
                      ['finance', 'Finance'],
                      ['research', 'Research'],
                      ['deep', 'Deep (15 Engines)'],
                    ].map(([topic, label]) => (
                      <button
                        key={topic}
                        type="button"
                        className={`pill-btn ${searchTopic === topic ? 'active' : ''}`}
                        onClick={() => setSearchTopic(topic)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <select
                      id="select-time-range"
                      aria-label="Time range"
                      className="compact-select"
                      value={searchTimeRange}
                      onChange={(e) => setSearchTimeRange(e.target.value)}
                    >
                      <option value="any">Any time</option>
                      <option value="day">Past 24 hours</option>
                      <option value="week">Past week</option>
                      <option value="month">Past month</option>
                      <option value="year">Past year</option>
                    </select>

                    <select
                      id="select-country"
                      aria-label="Country region"
                      className="compact-select"
                      value={searchCountry}
                      onChange={(e) => setSearchCountry(e.target.value)}
                    >
                      <option value="auto">Auto region</option>
                      <option value="id">Indonesia (ID)</option>
                      <option value="global">Global / US</option>
                    </select>

                    <label className="toggle-label">
                      <input
                        id="chk-include-images"
                        type="checkbox"
                        checked={includeImages}
                        onChange={(e) => setIncludeImages(e.target.checked)}
                      />
                      Images
                    </label>
                    <label className="toggle-label">
                      <input
                        id="chk-rerank-passages"
                        type="checkbox"
                        checked={rerankPassages || searchDepth === 'advanced'}
                        onChange={(e) => setRerankPassages(e.target.checked)}
                      />
                      Passage rerank
                    </label>
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={searchDepth === 'advanced'}
                        onChange={(e) => setSearchDepth(e.target.checked ? 'advanced' : 'basic')}
                      />
                      Deep extract
                    </label>
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={includeAnswer}
                        onChange={(e) => setIncludeAnswer(e.target.checked)}
                      />
                      Cited answer
                    </label>
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={bypassCache}
                        onChange={(e) => setBypassCache(e.target.checked)}
                      />
                      Fresh
                    </label>
                    <input
                      type="text"
                      className="text-input"
                      style={{ width: 195, padding: '5px 10px', fontSize: 12.5 }}
                      placeholder="Domain filter (e.g. kompas.com)"
                      value={includeDomainsText}
                      onChange={(e) => setIncludeDomainsText(e.target.value)}
                    />
                  </div>
                </div>
              </form>

              <div className="examples-row" style={{ gap: 6 }}>
                <span className="examples-label">Operators:</span>
                {OPERATOR_CHIPS.map((op) => (
                  <button
                    key={op.label}
                    type="button"
                    className="example-chip"
                    style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}
                    title={op.title}
                    onClick={() => insertOperator(op.insert)}
                  >
                    + {op.label}
                  </button>
                ))}
                <span className="examples-label" style={{ marginLeft: 8 }}>Try:</span>
                {SEARCH_EXAMPLES.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    className="example-chip"
                    onClick={() => {
                      setSearchQuery(ex);
                      runSearch(null, ex);
                    }}
                  >
                    {ex}
                  </button>
                ))}
              </div>
            </section>

            {searchError && (
              <div className="alert alert-error" role="alert">
                {searchError}
              </div>
            )}

            {searchData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span className="metric-chip">
                      <strong>{searchData.result_count}</strong> results
                      {searchData.candidates_merged ? ` (from ${searchData.candidates_merged} merged)` : ''}
                    </span>
                    <span className="metric-chip">
                      <strong>{searchData.unique_domains}</strong> domains
                    </span>
                    <span className="metric-chip">
                      <strong>{searchData.response_time_ms} ms</strong>
                    </span>
                    {typeof searchData.c_rank_ms === 'number' && (
                      <span className="badge badge-amber">C rank {searchData.c_rank_ms} ms</span>
                    )}
                    {typeof searchData.c_sem_ms === 'number' && searchData.c_sem_ms > 0 && (
                      <span className="badge badge-ok" title="Zero-cost C99 512-dim Subword & Bilingual Semantic Reranker">
                        C sem {searchData.c_sem_ms} ms
                      </span>
                    )}
                    {searchData.followup_context && (
                      <span className="badge badge-ok" title={`Resolved query: ${searchData.resolved_query || searchData.query}`}>
                        <CornerDownRight size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                        thread: {searchData.followup_context.slice(0, 32)}
                      </span>
                    )}
                    {searchData.parsed_operators && (
                      <span className="badge badge-amber" title="Native C99 search operator filters active">
                        ops: {[
                          ...(searchData.parsed_operators.include_sites || []).map((d) => `site:${d}`),
                          ...(searchData.parsed_operators.exclude_sites || []).map((d) => `-site:${d}`),
                          searchData.parsed_operators.filetype ? `filetype:${searchData.parsed_operators.filetype}` : null,
                          ...(searchData.parsed_operators.exact_phrases || []).map((p) => `"${p}"`),
                          ...(searchData.parsed_operators.excluded_terms || []).map((t) => `-${t}`),
                        ]
                          .filter(Boolean)
                          .join(' ')}
                        {searchData.operators_filtered > 0 ? ` (−${searchData.operators_filtered})` : ''}
                      </span>
                    )}
                    {searchData.country && (
                      <span className="badge badge-neutral">
                        <Globe size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                        {searchData.country.toUpperCase()}
                      </span>
                    )}
                    {searchData.time_range && searchData.time_range !== 'any' && (
                      <span className="badge badge-amber">
                        <Clock size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                        {searchData.time_range}
                      </span>
                    )}
                    {searchData.images?.length > 0 && (
                      <span className="badge badge-ok">
                        <ImageIcon size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                        {searchData.images.length} images
                      </span>
                    )}
                    {searchData.passage_reranked && (
                      <span className="badge badge-ok">
                        <Layers size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                        Passage-Grounded ({searchData.c_passage_ms} ms)
                      </span>
                    )}
                    {searchData.duplicates_collapsed > 0 && (
                      <span className="badge badge-ok" title={`C99 64-bit SimHash clustered ${searchData.duplicates_collapsed} near-duplicate story copies in ${searchData.c_simhash_ms} ms`}>
                        SimHash: {searchData.duplicates_collapsed} clustered ({searchData.c_simhash_ms} ms)
                      </span>
                    )}
                    {searchData.did_you_mean && (
                      <span className="badge badge-ok" title="Automatic spell correction">
                        spell-fix: {searchData.did_you_mean}
                      </span>
                    )}
                    {searchData.expanded_query && (
                      <span className="badge badge-amber" title="Concurrent multi-query entity expansion">
                        +exp: {searchData.expanded_query}
                      </span>
                    )}
                    <span className={`badge ${searchData.cache_hit ? 'badge-ok' : 'badge-neutral'}`}>
                      {searchData.cache_hit ? `CACHE HIT (${searchData.cache_tier})` : `LIVE · ${searchData.topic}`}
                    </span>
                  </div>

                  <div style={{ display: 'flex', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setShowRawSearch((v) => !v)}
                    >
                      <Code2 size={14} />
                      {showRawSearch ? 'Cards View' : 'Raw JSON'}
                    </button>
                    <button
                      id="btn-save-search"
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        handleSaveItem({
                          tool: 'search',
                          title: searchData.query,
                          queryText: searchData.query,
                          optionsObj: {
                            topic: searchData.topic,
                            timeRange: searchData.time_range,
                            country: searchData.country,
                            depth: searchData.search_depth,
                          },
                          resultCount: searchData.result_count,
                          latencyMs: searchData.response_time_ms,
                          topSummary: searchData.answer || searchData.results?.[0]?.snippet || '',
                        })
                      }
                    >
                      <Bookmark size={14} />
                      Save
                    </button>
                  </div>
                </div>

                {/* Engine telemetry chips */}
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 14 }}>
                  {(searchData.engines || []).map((eng) => (
                    <span
                      key={eng.engine}
                      className={`badge ${eng.ok ? 'badge-ok' : 'badge-neutral'}`}
                      title={eng.error || `${eng.count} hits`}
                    >
                      {eng.engine}: {eng.ok ? `${eng.count} (${eng.latency_ms}ms)` : eng.error || '0'}
                    </span>
                  ))}
                </div>

                {/* Google-style Vertical Sub-Tabs: All | Images | Videos | News */}
                {!showRawSearch && (
                  <div className="vertical-tabs" role="tablist" aria-label="Search vertical view">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={searchVertical === 'all'}
                      className={`vertical-tab ${searchVertical === 'all' ? 'active' : ''}`}
                      onClick={() => setSearchVertical('all')}
                    >
                      <Search size={14} />
                      All ({searchData.result_count || 0})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={searchVertical === 'images'}
                      className={`vertical-tab ${searchVertical === 'images' ? 'active' : ''}`}
                      onClick={() => setSearchVertical('images')}
                    >
                      <ImageIcon size={14} />
                      Images ({searchData.images?.length || 0})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={searchVertical === 'videos'}
                      className={`vertical-tab ${searchVertical === 'videos' ? 'active' : ''}`}
                      onClick={() => setSearchVertical('videos')}
                    >
                      <Video size={14} />
                      Videos ({searchData.videos?.length || 0})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={searchVertical === 'news'}
                      className={`vertical-tab ${searchVertical === 'news' ? 'active' : ''}`}
                      onClick={() => {
                        setSearchVertical('news');
                        if (searchData.topic !== 'news' && !(searchData.results || []).some((r) => r.published_date)) {
                          setSearchTopic('news');
                          runSearch(null, searchData.query, { topic: 'news', vertical: 'news' });
                        }
                      }}
                    >
                      <Newspaper size={14} />
                      News ({(searchData.results || []).filter((r) => r.published_date || (r.sources || []).some((s) => s.includes('news'))).length})
                    </button>
                  </div>
                )}

                {showRawSearch ? (
                  <pre className="code-block">{JSON.stringify(searchData, null, 2)}</pre>
                ) : searchVertical === 'images' ? (
                  <div>
                    {searchData.images?.length > 0 ? (
                      <div className="image-grid-full" aria-label="Images gallery">
                        {searchData.images.map((img, i) => (
                          <button
                            key={img.url}
                            type="button"
                            className="image-card"
                            style={{ padding: 0, textAlign: 'left', cursor: 'pointer' }}
                            onClick={() => setLightboxIdx(i)}
                            title={img.description || searchData.query}
                          >
                            <img
                              src={img.thumbnail || img.url}
                              alt={img.description || searchData.query}
                              loading="lazy"
                              referrerPolicy="no-referrer"
                              onError={(ev) => {
                                ev.currentTarget.closest('.image-card').style.display = 'none';
                              }}
                            />
                            <span className="image-caption">{img.description || img.source}</span>
                            <span style={{ padding: '0 8px 6px', fontSize: 11, color: 'var(--ink-muted)' }}>
                              {img.source}
                            </span>
                          </button>
                        ))}
                      </div>
                    ) : (
                      <div className="alert alert-info">
                        No verified on-topic images were found for this query (off-topic decoy images are automatically filtered out).
                      </div>
                    )}
                  </div>
                ) : searchVertical === 'videos' ? (
                  <div>
                    {searchData.videos?.length > 0 ? (
                      <div className="video-grid" aria-label="Video results">
                        {searchData.videos.map((v) => {
                          const isPlaying = playingVideoId === `${v.platform}:${v.video_id}`;
                          return (
                            <article key={`${v.platform}:${v.video_id}`} className="video-card">
                              {isPlaying ? (
                                <iframe
                                  className="video-embed-frame"
                                  src={v.embed_url}
                                  title={v.title}
                                  allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                                  allowFullScreen
                                />
                              ) : (
                                <div
                                  className="video-thumb-wrap"
                                  onClick={() => setPlayingVideoId(`${v.platform}:${v.video_id}`)}
                                  role="button"
                                  tabIndex={0}
                                  onKeyDown={(ev) => {
                                    if (ev.key === 'Enter' || ev.key === ' ') {
                                      setPlayingVideoId(`${v.platform}:${v.video_id}`);
                                    }
                                  }}
                                >
                                  {v.thumbnail && (
                                    <img
                                      src={v.thumbnail}
                                      alt={v.title}
                                      loading="lazy"
                                      referrerPolicy="no-referrer"
                                    />
                                  )}
                                  <span className="video-play-btn" aria-label={`Play ${v.title}`}>
                                    <Play size={22} />
                                  </span>
                                </div>
                              )}
                              <div className="video-card-body">
                                <a
                                  href={v.url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="result-title"
                                  style={{ fontSize: 14 }}
                                >
                                  <span>{v.title}</span>
                                  <ExternalLink size={12} />
                                </a>
                                <div className="result-meta" style={{ marginTop: 4 }}>
                                  <span className="badge badge-neutral">{v.platform}</span>
                                  <span>{v.domain}</span>
                                  {v.published_date && <span>· {formatDate(v.published_date)}</span>}
                                </div>
                                {v.snippet && (
                                  <p className="result-snippet" style={{ fontSize: 12.5, marginTop: 6 }}>
                                    {v.snippet}
                                  </p>
                                )}
                              </div>
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="alert alert-info">
                        No playable videos surfaced in the top results for this query. Try adding "video" or "review" to your search.
                      </div>
                    )}
                  </div>
                ) : (
                  <>
                    {searchVertical === 'news' && (
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, gap: 8, flexWrap: 'wrap' }}>
                        <span style={{ fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                          Showing date-prioritized coverage with C99 SimHash wire-copy clustering.
                        </span>
                        {searchData.topic !== 'news' && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => {
                              setSearchTopic('news');
                              runSearch(null, searchData.query, { topic: 'news', vertical: 'news' });
                            }}
                          >
                            <Newspaper size={13} />
                            Re-run across dedicated News engines
                          </button>
                        )}
                      </div>
                    )}

                    {searchVertical === 'all' && searchData.instant_card && (
                      <InstantCardView card={searchData.instant_card} />
                    )}

                    {searchVertical === 'all' && searchData.answer && (
                      <div className="answer-box">
                        <div className="answer-label">
                          <Sparkles size={14} />
                          Extractive Cited Summary
                        </div>
                        <MarkdownView
                          content={searchData.answer}
                          sources={searchData.results || []}
                          onCitationClick={(refNum) => scrollToCitation('search', refNum)}
                          compact
                        />
                      </div>
                    )}

                    {searchVertical === 'all' && searchData.images?.length > 0 && (
                      <div className="image-strip" aria-label="Search images">
                        {searchData.images.slice(0, 6).map((img, i) => (
                          <button
                            key={img.url}
                            type="button"
                            className="image-card"
                            style={{ padding: 0, textAlign: 'left', cursor: 'pointer' }}
                            onClick={() => setLightboxIdx(i)}
                            title={img.description || searchData.query}
                          >
                            <img
                              src={img.thumbnail || img.url}
                              alt={img.description || searchData.query}
                              loading="lazy"
                              referrerPolicy="no-referrer"
                              onError={(ev) => {
                                ev.currentTarget.closest('.image-card').style.display = 'none';
                              }}
                            />
                            <span className="image-caption">{img.description || img.source}</span>
                          </button>
                        ))}
                      </div>
                    )}

                    <div className={searchVertical === 'all' && searchData.knowledge_panel ? 'search-with-kp' : ''}>
                      <div className="result-list">
                        {(searchVertical === 'news'
                          ? [...(searchData.results || [])].sort((a, b) => {
                              const da = a.published_date ? Date.parse(a.published_date) || 0 : 0;
                              const db = b.published_date ? Date.parse(b.published_date) || 0 : 0;
                              return db - da || (b.score || 0) - (a.score || 0);
                            })
                          : searchData.results || []
                        ).map((r, idx) => (
                          <article
                            key={r.url}
                            id={`search-source-${idx + 1}`}
                            className={`result-item ${highlightedSource === `search-${idx + 1}` ? 'source-highlight' : ''}`}
                          >
                            <div className="result-head">
                              <div>
                                <a
                                  href={r.url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="result-title"
                                  onClick={() => sendDomainFeedback(r.domain, 'click', true)}
                                >
                                  <span>
                                    [{idx + 1}] {r.title}
                                  </span>
                                  <ExternalLink size={13} />
                                </a>
                                <div className="result-meta">
                                  <span>{r.domain}</span>
                                  <span>·</span>
                                  <span>{(r.sources || []).join(', ')}</span>
                                  {r.document_type === 'pdf' && (
                                    <span className="badge badge-pdf">
                                      PDF{r.page_count ? ` · ${r.page_count}p` : ''}
                                    </span>
                                  )}
                                  {r.published_date && (
                                    <>
                                      <span>·</span>
                                      <span>{formatDate(r.published_date)}</span>
                                    </>
                                  )}
                                  {r.passage_score > 0 && (
                                    <span className="badge badge-ok" title={`Best passage matched across ${r.passages_scanned || 0} windows`}>
                                      passage {r.passage_score}
                                    </span>
                                  )}
                                  {r.signals?.semantic > 0.15 && (
                                    <span className="badge badge-ok" title="C99 512-dim subword & bilingual semantic similarity">
                                      sem {r.signals.semantic}
                                    </span>
                                  )}
                                  {r.signals?.fuzzy > 0 && (
                                    <span className="badge badge-amber" title="Character 3-gram fuzzy match">
                                      fuzzy {r.signals.fuzzy}
                                    </span>
                                  )}
                                  {r.signals?.phonetic > 0 && (
                                    <span className="badge badge-amber" title="C99 phonetic consonant-skeleton typo match">
                                      phonetic {r.signals.phonetic}
                                    </span>
                                  )}
                                  {r.signals?.cross_lingual > 0 && (
                                    <span className="badge badge-ok" title="C99 cross-lingual EN↔ID match">
                                      EN↔ID {r.signals.cross_lingual}
                                    </span>
                                  )}
                                  {(r.navboost > 0 || (domainFeedbackMap[r.domain]?.authorityDelta || 0) > 0) && (
                                    <span className="badge badge-ok" title="Personal Mini-Navboost domain boost">
                                      boosted +{r.navboost || domainFeedbackMap[r.domain]?.authorityDelta}
                                    </span>
                                  )}
                                </div>
                                {r.rich_snippet && <RichSnippetBar snippet={r.rich_snippet} />}
                              </div>
                              <span className="score-pill">score {r.score}</span>
                            </div>

                            {r.social_data ? (
                              <SocialCardView social={r.social_data} url={r.url} onExtractUrl={openAndExtractUrl} />
                            ) : (
                              <p className="result-snippet">{r.snippet}</p>
                            )}

                            {r.also_covered_by?.length > 0 && (
                              <div className="cluster-box">
                                <button
                                  type="button"
                                  className="cluster-toggle"
                                  onClick={() =>
                                    setExpandedClusters((prev) => ({
                                      ...prev,
                                      [r.url]: !prev[r.url],
                                    }))
                                  }
                                >
                                  <ChevronDown
                                    size={14}
                                    style={{
                                      transform: expandedClusters[r.url] ? 'rotate(180deg)' : 'none',
                                      transition: 'transform 140ms ease',
                                    }}
                                  />
                                  Also covered by {r.also_covered_by.length} similar{' '}
                                  {r.also_covered_by.length === 1 ? 'source' : 'sources'} (C99 SimHash cluster)
                                </button>
                                {expandedClusters[r.url] && (
                                  <div className="cluster-list">
                                    {r.also_covered_by.map((alt) => (
                                      <div key={alt.url} className="cluster-item">
                                        <a href={alt.url} target="_blank" rel="noopener noreferrer" style={{ fontWeight: 500 }}>
                                          {alt.title}
                                        </a>
                                        <span style={{ color: 'var(--ink-muted)', whiteSpace: 'nowrap', fontSize: 11.5 }}>
                                          {alt.domain} · Δ{alt.sim_hamming}b
                                        </span>
                                      </div>
                                    ))}
                                  </div>
                                )}
                              </div>
                            )}

                            <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => {
                                  setExtractInput(r.url);
                                  setActiveTab('extract');
                                }}
                              >
                                <FileText size={13} />
                                Extract
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => {
                                  setExtractInput(r.url);
                                  setExtractMode('camoufox');
                                  setActiveTab('extract');
                                }}
                              >
                                <Layers size={13} />
                                Camoufox
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => {
                                  setCrawlUrl(r.url);
                                  setCrawlInstructions(searchQuery);
                                  setCrawlAction('crawl');
                                  setActiveTab('crawl');
                                }}
                              >
                                <Network size={13} />
                                Crawl site
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                onClick={() => {
                                  setSimilarUrl(r.url);
                                  setActiveTab('similar');
                                }}
                              >
                                <Compass size={13} />
                                Find similar
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                title={`Boost ${r.domain} in future searches`}
                                onClick={() => sendDomainFeedback(r.domain, 'boost')}
                              >
                                <ThumbsUp size={13} />
                                Boost
                              </button>
                              <button
                                type="button"
                                className="btn btn-danger-ghost btn-sm"
                                title={`Hide ${r.domain} from future searches`}
                                onClick={() => sendDomainFeedback(r.domain, 'block')}
                              >
                                <Ban size={13} />
                                Block
                              </button>
                              {r.raw_content && (
                                <button
                                  type="button"
                                  className="btn btn-secondary btn-sm"
                                  onClick={() =>
                                    setExpandedContentIdx((cur) => (cur === idx ? null : idx))
                                  }
                                >
                                  {expandedContentIdx === idx
                                    ? 'Hide extracted Markdown'
                                    : `View Markdown (${r.word_count || 0} words)`}
                                </button>
                              )}
                            </div>

                            {r.raw_content && expandedContentIdx === idx && (
                              <div className="markdown-preview" style={{ marginTop: 12, whiteSpace: 'normal' }}>
                                <MarkdownView content={r.raw_content} compact />
                              </div>
                            )}
                          </article>
                        ))}
                      </div>
                      {searchVertical === 'all' && searchData.knowledge_panel && (
                        <KnowledgePanelView panel={searchData.knowledge_panel} />
                      )}
                    </div>

                    {/* Perplexity-Style Follow-Up Thread & Suggested Follow-Ups */}
                    <div className="followup-box" aria-label="Conversational follow-up">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8, flexWrap: 'wrap' }}>
                        <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-secondary)', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                          <CornerDownRight size={14} style={{ color: 'var(--accent)' }} />
                          Follow-Up Thread
                        </span>
                        {searchHistory.length > 1 && (
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => setSearchHistory([searchData.query])}
                          >
                            New Thread
                          </button>
                        )}
                      </div>
                      {searchHistory.length > 0 && (
                        <div className="followup-thread">
                          {searchHistory.map((turn, tIdx) => (
                            <span key={`${turn}-${tIdx}`} className="followup-turn">
                              #{tIdx + 1} {turn}
                            </span>
                          ))}
                        </div>
                      )}
                      {searchData.suggested_followups?.length > 0 && (
                        <div className="examples-row" style={{ marginTop: 0, marginBottom: 10 }}>
                          {searchData.suggested_followups.map((fq) => (
                            <button
                              key={fq}
                              type="button"
                              className="example-chip"
                              disabled={searchLoading}
                              onClick={() => runSearch(null, fq, { isFollowup: true })}
                            >
                              <CornerDownRight size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                              {fq}
                            </button>
                          ))}
                        </div>
                      )}
                      <form
                        onSubmit={(ev) => {
                          ev.preventDefault();
                          if (searchFollowupInput.trim()) {
                            runSearch(null, searchFollowupInput.trim(), { isFollowup: true });
                          }
                        }}
                        className="search-bar-row"
                        style={{ marginBottom: 0 }}
                      >
                        <input
                          id="input-search-followup"
                          type="text"
                          className="text-input"
                          value={searchFollowupInput}
                          onChange={(e) => setSearchFollowupInput(e.target.value)}
                          placeholder="Ask a follow-up question in this thread (e.g. compare its price or latest news)..."
                        />
                        <button
                          type="submit"
                          className="btn btn-secondary"
                          disabled={searchLoading || !searchFollowupInput.trim()}
                        >
                          <Send size={14} />
                          Follow Up
                        </button>
                      </form>
                    </div>
                  </>
                )}

                {/* Full Image Lightbox Modal */}
                {lightboxIdx !== null && searchData.images?.[lightboxIdx] && (
                  <div
                    className="lightbox-backdrop"
                    role="dialog"
                    aria-modal="true"
                    aria-label="Image preview"
                    onClick={() => setLightboxIdx(null)}
                  >
                    <div className="lightbox-dialog" onClick={(ev) => ev.stopPropagation()}>
                      <div className="lightbox-img-wrap">
                        <img
                          src={searchData.images[lightboxIdx].url}
                          alt={searchData.images[lightboxIdx].description || searchData.query}
                          referrerPolicy="no-referrer"
                        />
                      </div>
                      <div className="lightbox-footer">
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <div style={{ fontWeight: 600, fontSize: 14 }}>
                            {searchData.images[lightboxIdx].description || searchData.query}
                          </div>
                          <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
                            {searchData.images[lightboxIdx].source} · {lightboxIdx + 1} / {searchData.images.length}
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() =>
                              setLightboxIdx((cur) =>
                                cur === 0 ? searchData.images.length - 1 : cur - 1
                              )
                            }
                          >
                            <ChevronLeft size={14} /> Prev
                          </button>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() =>
                              setLightboxIdx((cur) => (cur + 1) % searchData.images.length)
                            }
                          >
                            Next <ChevronRight size={14} />
                          </button>
                          <a
                            href={searchData.images[lightboxIdx].page_url || searchData.images[lightboxIdx].url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="btn btn-primary btn-sm"
                          >
                            Open <ExternalLink size={13} />
                          </a>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => setLightboxIdx(null)}
                            aria-label="Close preview"
                          >
                            <X size={16} />
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </section>
            )}
          </>
        )}

        {/* TAB 2: DEEP RESEARCH (/api/research) */}
        {activeTab === 'research' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Autonomous Deep Research</h2>
                  <p className="panel-sub">
                    Plans sub-queries, runs parallel 29-source web + PDF extraction, and synthesizes a
                    structured multi-section Markdown report with inline citations — 100% free via
                    native C99 or optionally upgraded with your own LLM API key (never stored).
                  </p>
                </div>
              </div>

              <form onSubmit={runResearch}>
                <div className="search-bar-row">
                  <input
                    id="input-research-query"
                    type="text"
                    className="text-input"
                    value={researchQuery}
                    onChange={(e) => setResearchQuery(e.target.value)}
                    placeholder="Ask a complex research question (e.g. FastAPI vs Flask performance 2026)"
                  />
                  <button
                    id="btn-run-research"
                    type="submit"
                    className="btn btn-primary"
                    disabled={researchLoading}
                  >
                    {researchLoading ? <span className="spinner" /> : <BookOpen size={15} />}
                    {researchLoading ? 'Researching...' : 'Run Deep Research'}
                  </button>
                </div>

                <div className="controls-row">
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                    <div className="pill-group" role="group" aria-label="Research depth">
                      <button
                        type="button"
                        className={`pill-btn ${researchDepth === 'standard' ? 'active' : ''}`}
                        onClick={() => setResearchDepth('standard')}
                      >
                        Standard (3 angles · 6 sources)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${researchDepth === 'deep' ? 'active' : ''}`}
                        onClick={() => setResearchDepth('deep')}
                      >
                        Deep (5 angles · 10 sources)
                      </button>
                    </div>

                    <select
                      className="select-input"
                      value={researchCountry}
                      onChange={(e) => setResearchCountry(e.target.value)}
                      aria-label="Research region"
                    >
                      <option value="auto">Region: Auto</option>
                      <option value="id">Indonesia (ID)</option>
                      <option value="global">Global (EN)</option>
                    </select>

                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={showByok}
                        onChange={(e) => setShowByok(e.target.checked)}
                      />
                      Optional BYOK LLM Synthesis
                    </label>
                  </div>
                </div>

                {showByok && (
                  <div className="byok-box">
                    <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                      <strong>Bring Your Own Key (Optional):</strong> Sent directly to your chosen LLM
                      for this request only — never logged or stored on ScoutSearch servers. Leave empty
                      to use free C99 synthesis.
                    </div>
                    <div className="byok-grid">
                      <select
                        className="select-input"
                        value={byokProvider}
                        onChange={(e) => setByokProvider(e.target.value)}
                        aria-label="BYOK LLM provider"
                      >
                        <option value="gemini">Google Gemini</option>
                        <option value="openai">OpenAI / Compatible</option>
                        <option value="anthropic">Anthropic Claude</option>
                      </select>
                      <input
                        type="password"
                        className="text-input"
                        value={byokApiKey}
                        onChange={(e) => setByokApiKey(e.target.value)}
                        placeholder="API Key (sk-... / AIza...)"
                        autoComplete="off"
                      />
                      <input
                        type="text"
                        className="text-input"
                        value={byokModel}
                        onChange={(e) => setByokModel(e.target.value)}
                        placeholder="Model (optional, e.g. gemini-2.5-flash)"
                      />
                      {byokProvider === 'openai' && (
                        <input
                          type="url"
                          className="text-input"
                          value={byokBaseUrl}
                          onChange={(e) => setByokBaseUrl(e.target.value)}
                          placeholder="Custom Base URL (OpenRouter/Groq)"
                        />
                      )}
                    </div>
                  </div>
                )}

                <div className="chips-row">
                  <span style={{ fontSize: 12, color: 'var(--ink-muted)' }}>Try:</span>
                  {RESEARCH_EXAMPLES.map((ex) => (
                    <button
                      key={ex}
                      type="button"
                      className="chip"
                      onClick={() => {
                        setResearchQuery(ex);
                        runResearch(null, ex);
                      }}
                    >
                      {ex}
                    </button>
                  ))}
                </div>
              </form>
            </section>

            {researchError && (
              <div className="alert alert-error" role="alert">
                {researchError}
              </div>
            )}

            {researchLoading && !researchData && (
              <section className="panel">
                <div className="stream-panel" aria-live="polite">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600, fontSize: 14, color: 'var(--accent)' }}>
                      <span className="spinner" style={{ borderTopColor: 'var(--accent)', borderColor: '#b9ddd4' }} />
                      {streamStage || 'Running autonomous Deep Research...'}
                    </div>
                    <span className="badge badge-ok">{streamProgress}%</span>
                  </div>
                  <div className="stream-progress-track">
                    <div className="stream-progress-fill" style={{ width: `${Math.max(5, streamProgress)}%` }} />
                  </div>
                  {streamSubqueries.length > 0 && (
                    <div className="stream-pills">
                      {streamSubqueries.map((sq, i) => (
                        <span key={`${sq.label}-${i}`} className="badge badge-ok">
                          ✓ {sq.label} ({sq.result_count} hits · {sq.latency_ms}ms)
                        </span>
                      ))}
                    </div>
                  )}
                  {streamSources.length > 0 && (
                    <div className="stream-pills" style={{ marginTop: 8 }}>
                      {streamSources.map((src) => (
                        <span key={src.url} className="badge badge-neutral">
                          [{src.ref_idx}] {src.domain} ({src.document_type === 'pdf' ? `PDF ${src.page_count || '?'}p` : `${src.word_count}w`})
                        </span>
                      ))}
                    </div>
                  )}
                </div>
                {streamReport && (
                  <div className="research-report-box" style={{ whiteSpace: 'normal' }}>
                    <MarkdownView content={streamReport} sources={streamSources} />
                  </div>
                )}
              </section>
            )}

            {researchData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      <strong>{researchData.source_count}</strong> sources ({researchData.total_words_analyzed?.toLocaleString()} words)
                    </span>
                    <span>
                      <strong>{researchData.response_time_ms} ms</strong> total
                    </span>
                    <span className="badge badge-ok">
                      {researchData.synthesis_mode} ({researchData.synthesis_model})
                    </span>
                    <span className="badge badge-neutral">
                      C99 synth: {researchData.c_synth_ms} ms
                    </span>
                    {researchData.followup_context && (
                      <span className="badge badge-ok" title={`Resolved: ${researchData.resolved_query || researchData.query}`}>
                        <CornerDownRight size={11} style={{ marginRight: 3, verticalAlign: '-1px' }} />
                        thread: {researchData.followup_context.slice(0, 32)}
                      </span>
                    )}
                    {researchData.pdf_sources_extracted > 0 && (
                      <span className="badge badge-pdf">
                        {researchData.pdf_sources_extracted} PDF(s) parsed
                      </span>
                    )}
                    {researchData.cache_hit && (
                      <span className="badge badge-ok">CACHE ({researchData.cache_tier})</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setResearchViewRaw((v) => !v)}
                    >
                      <Code2 size={14} />
                      {researchViewRaw ? 'Rendered View' : 'Raw Markdown'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => copyText(researchData.report, 'research-md')}
                    >
                      {copiedId === 'research-md' ? <Check size={14} /> : <Copy size={14} />}
                      Copy Markdown
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        downloadFile(researchData.report || '', `scoutsearch-research-${Date.now()}.md`, 'text/markdown')
                      }
                    >
                      <Download size={14} />
                      Download .md
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        handleSaveItem({
                          tool: 'research',
                          title: researchData.query,
                          queryText: researchData.query,
                          optionsObj: { depth: researchData.depth, mode: researchData.synthesis_mode },
                          resultCount: researchData.source_count,
                          latencyMs: researchData.response_time_ms,
                          topSummary: researchData.executive_summary || '',
                        })
                      }
                    >
                      <Bookmark size={14} />
                      Save
                    </button>
                  </div>
                </div>

                {researchData.llm_fallback_reason && (
                  <div className="alert alert-info" style={{ marginBottom: 14, fontSize: 12.5 }}>
                    BYOK LLM unavailable ({researchData.llm_fallback_reason}); synthesized seamlessly with free native C99 engine.
                  </div>
                )}

                {researchData.instant_card && <InstantCardView card={researchData.instant_card} />}

                {researchData.subqueries?.length > 0 && (
                  <div className="research-plan-grid">
                    {researchData.subqueries.map((sq, idx) => (
                      <div key={`${sq.label}-${idx}`} className="research-step-card">
                        <div className="research-step-title">{sq.label}</div>
                        <div className="research-step-meta">
                          {sq.result_count} hits · {sq.latency_ms} ms
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {researchViewRaw ? (
                  <pre className="code-block">{researchData.report}</pre>
                ) : (
                  <div className="research-report-box" style={{ whiteSpace: 'normal' }}>
                    <MarkdownView
                      content={researchData.report}
                      sources={researchData.sources || []}
                      onCitationClick={(refNum) => scrollToCitation('research', refNum)}
                    />
                  </div>
                )}

                {researchData.sources?.length > 0 && (
                  <div style={{ marginTop: 18 }}>
                    <h3 style={{ fontSize: 14, margin: '0 0 10px', color: 'var(--ink-secondary)' }}>
                      Verified Sources ({researchData.sources.length})
                    </h3>
                    <div className="result-list">
                      {researchData.sources.map((src) => (
                        <article
                          key={src.url}
                          id={`research-source-${src.ref_idx}`}
                          className={`result-item ${highlightedSource === `research-${src.ref_idx}` ? 'source-highlight' : ''}`}
                          style={{ padding: '12px 14px' }}
                        >
                          <div className="result-head">
                            <div>
                              <a href={src.url} target="_blank" rel="noopener noreferrer" className="result-title">
                                [{src.ref_idx}] {src.title}
                                <ExternalLink size={12} />
                              </a>
                              <div className="result-meta">
                                <span>{src.domain}</span>
                                <span>·</span>
                                <span>{src.word_count} words</span>
                                {src.document_type === 'pdf' && (
                                  <span className="badge badge-pdf">PDF · {src.page_count || '?'}p</span>
                                )}
                                <span className={`badge ${src.extracted ? 'badge-ok' : 'badge-neutral'}`}>
                                  {src.extracted ? 'Full Text' : 'Snippet'}
                                </span>
                              </div>
                            </div>
                          </div>
                        </article>
                      ))}
                    </div>
                  </div>
                )}

                {/* Deep Research Follow-Up Thread */}
                <div className="followup-box" aria-label="Deep Research follow-up">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--ink-secondary)', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <CornerDownRight size={14} style={{ color: 'var(--accent)' }} />
                      Continue Research Thread
                    </span>
                    {researchHistory.length > 1 && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => setResearchHistory([researchData.query])}
                      >
                        New Thread
                      </button>
                    )}
                  </div>
                  {researchHistory.length > 0 && (
                    <div className="followup-thread">
                      {researchHistory.map((turn, tIdx) => (
                        <span key={`${turn}-${tIdx}`} className="followup-turn">
                          #{tIdx + 1} {turn}
                        </span>
                      ))}
                    </div>
                  )}
                  {researchData.suggested_followups?.length > 0 && (
                    <div className="examples-row" style={{ marginTop: 0, marginBottom: 10 }}>
                      {researchData.suggested_followups.map((fq) => (
                        <button
                          key={fq}
                          type="button"
                          className="example-chip"
                          disabled={researchLoading}
                          onClick={() => runResearch(null, fq, { isFollowup: true })}
                        >
                          <CornerDownRight size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                          {fq}
                        </button>
                      ))}
                    </div>
                  )}
                  <form
                    onSubmit={(ev) => {
                      ev.preventDefault();
                      if (researchFollowupInput.trim()) {
                        runResearch(null, researchFollowupInput.trim(), { isFollowup: true });
                      }
                    }}
                    className="search-bar-row"
                    style={{ marginBottom: 0 }}
                  >
                    <input
                      id="input-research-followup"
                      type="text"
                      className="text-input"
                      value={researchFollowupInput}
                      onChange={(e) => setResearchFollowupInput(e.target.value)}
                      placeholder="Drill deeper into this topic (e.g. benchmark numbers, risks, or Indonesian adoption)..."
                    />
                    <button
                      type="submit"
                      className="btn btn-secondary"
                      disabled={researchLoading || !researchFollowupInput.trim()}
                    >
                      <Send size={14} />
                      Research Follow-Up
                    </button>
                  </form>
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 3: EXTRACT & PDF */}
        {activeTab === 'extract' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Clean HTML, PDF &amp; TikTok/Instagram Extractor</h2>
                  <p className="panel-sub">
                    Fetch up to 10 public web pages, <code>.pdf</code> documents, or public{' '}
                    <strong>TikTok &amp; Instagram</strong> videos, reels, posts &amp; profiles at $0.
                    Uses native C99 readability, C++ PDFium (<code>pypdfium2</code>), and public
                    TikTok SSR/oEmbed + Instagram embed parsers (respects login walls).
                  </p>
                </div>
              </div>
              <form onSubmit={runExtract}>
                <textarea
                  id="input-extract-urls"
                  className="textarea-input"
                  value={extractInput}
                  onChange={(e) => setExtractInput(e.target.value)}
                  placeholder="Enter one or more public https:// HTML, .pdf, TikTok, or Instagram URLs (one per line)"
                />
                <div className="chips-row" style={{ marginTop: 8 }}>
                  <span style={{ fontSize: 12, color: 'var(--ink-muted)' }}>Try:</span>
                  {EXTRACT_PRESETS.map((p) => (
                    <button
                      key={p.url}
                      type="button"
                      className="chip"
                      onClick={() => setExtractInput(p.url)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
                <div className="controls-row">
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                    <div className="pill-group" role="group" aria-label="Scrape engine mode">
                      <button
                        id="btn-mode-fast"
                        type="button"
                        className={`pill-btn ${extractMode === 'fast' ? 'active' : ''}`}
                        onClick={() => setExtractMode('fast')}
                      >
                        Fast HTTP + C
                      </button>
                      <button
                        id="btn-mode-camoufox"
                        type="button"
                        className={`pill-btn ${extractMode === 'camoufox' ? 'active' : ''}`}
                        onClick={() => setExtractMode('camoufox')}
                      >
                        Camoufox Mode
                      </button>
                    </div>
                    <div className="pill-group" role="group" aria-label="Output format">
                      <button
                        type="button"
                        className={`pill-btn ${extractFormat === 'rendered' ? 'active' : ''}`}
                        onClick={() => setExtractFormat('rendered')}
                      >
                        Rendered
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${extractFormat === 'markdown' ? 'active' : ''}`}
                        onClick={() => setExtractFormat('markdown')}
                      >
                        Raw MD
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${extractFormat === 'text' ? 'active' : ''}`}
                        onClick={() => setExtractFormat('text')}
                      >
                        Plain Text
                      </button>
                    </div>
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={showExtractSchema}
                        onChange={(e) => setShowExtractSchema(e.target.checked)}
                      />
                      <Braces size={13} />
                      JSON Schema Extract ($0)
                    </label>
                    {extractMode === 'camoufox' && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => setShowWorkerConfig((v) => !v)}
                      >
                        <Server size={13} />
                        {showWorkerConfig ? 'Hide Worker Config' : 'Camoufox Worker URL'}
                      </button>
                    )}
                  </div>
                  <button
                    id="btn-run-extract"
                    type="submit"
                    className="btn btn-primary"
                    disabled={extractLoading}
                  >
                    {extractLoading ? <span className="spinner" /> : <FileText size={15} />}
                    {extractLoading
                      ? extractMode === 'camoufox'
                        ? 'Scraping (Camoufox)...'
                        : 'Extracting...'
                      : extractMode === 'camoufox'
                        ? 'Scrape with Camoufox Mode'
                        : 'Extract Content'}
                  </button>
                </div>

                {showExtractSchema && (
                  <div className="byok-box">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <strong style={{ fontSize: 12.5 }}>Firecrawl / Exa-Style Structured JSON Extraction ($0 Native Schema.org + KV)</strong>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {SCHEMA_PRESETS.map((sp) => (
                          <button
                            key={sp.label}
                            type="button"
                            className="chip"
                            onClick={() => setExtractSchemaText(sp.schema)}
                          >
                            {sp.label}
                          </button>
                        ))}
                      </div>
                    </div>
                    <textarea
                      className="textarea-input"
                      style={{ marginTop: 8, minHeight: 96, fontFamily: 'var(--font-mono)', fontSize: 12 }}
                      value={extractSchemaText}
                      onChange={(e) => setExtractSchemaText(e.target.value)}
                      placeholder='{"name": "string", "price": "number", "currency": "string", "specs": ["string"]}'
                    />
                    <input
                      type="text"
                      className="text-input"
                      style={{ marginTop: 8 }}
                      value={extractPromptText}
                      onChange={(e) => setExtractPromptText(e.target.value)}
                      placeholder="Optional extraction prompt / hint (e.g. Extract product price in IDR and key specs)"
                    />
                  </div>
                )}

                {extractMode === 'camoufox' && showWorkerConfig && (
                  <div className="byok-box">
                    <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                      <strong>External Camoufox Render Worker (Optional):</strong> Deep SPA Hydration v2 (Next.js RSC, Nuxt 3, Remix, Apollo &amp; JSON-LD) runs built-in at $0. For full headless Firefox JS rendering, connect your deployed <code>camoufox-worker</code> URL below (never stored on server).
                    </div>
                    <div className="byok-grid" style={{ alignItems: 'center' }}>
                      <input
                        type="url"
                        className="text-input"
                        value={camoufoxWorkerUrl}
                        onChange={(e) => setCamoufoxWorkerUrl(e.target.value)}
                        placeholder="https://scoutsearch-camoufox-xxxx.run.app"
                      />
                      <input
                        type="password"
                        className="text-input"
                        value={camoufoxWorkerKey}
                        onChange={(e) => setCamoufoxWorkerKey(e.target.value)}
                        placeholder="X-Worker-Key (optional)"
                        autoComplete="off"
                      />
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={workerTesting}
                        onClick={testCamoufoxWorker}
                      >
                        {workerTesting ? <span className="spinner" /> : <Server size={13} />}
                        Test Worker Health
                      </button>
                    </div>
                    {workerTestResult && (
                      <div style={{ marginTop: 8, fontSize: 12.5 }}>
                        {workerTestResult.connected ? (
                          <span className="badge badge-ok">
                            Connected to {workerTestResult.worker_host} ({workerTestResult.service} {workerTestResult.version}, {workerTestResult.latency_ms} ms)
                          </span>
                        ) : (
                          <span className="badge badge-fail">{workerTestResult.error || 'Connection failed'}</span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </form>
            </section>

            {extractError && (
              <div className="alert alert-error" role="alert">
                {extractError}
              </div>
            )}

            {extractData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      <strong>{extractData.succeeded}</strong>/{extractData.total_urls} extracted
                    </span>
                    <span>
                      <strong>{extractData.response_time_ms} ms</strong> total
                    </span>
                    <span className={`badge ${extractData.mode === 'camoufox' ? 'badge-amber' : 'badge-neutral'}`}>
                      mode: {extractData.mode || 'fast'}
                    </span>
                    {extractData.schema_applied && (
                      <span className="badge badge-ok">JSON Schema Applied</span>
                    )}
                    {extractData.camoufox_status?.active_engine && (
                      <span className="badge badge-ok">
                        engine: {extractData.camoufox_status.active_engine}
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      handleSaveItem({
                        tool: 'extract',
                        title: extractData.results?.[0]?.title || extractInput.slice(0, 80),
                        queryText: extractInput,
                        optionsObj: { format: extractFormat, mode: extractMode },
                        resultCount: extractData.succeeded,
                        latencyMs: extractData.response_time_ms,
                        topSummary: extractData.results?.[0]?.excerpt || '',
                      })
                    }
                  >
                    <Bookmark size={14} />
                    Save
                  </button>
                </div>

                {extractData.camoufox_status?.mode_note && (
                  <div className="alert alert-info" style={{ marginBottom: 14, fontSize: 12.5 }}>
                    <span>{extractData.camoufox_status.mode_note}</span>
                  </div>
                )}

                <div className="result-list">
                  {(extractData.results || []).map((item) => (
                    <article key={item.url} className="result-item">
                      <div className="result-head">
                        <div>
                          <a
                            href={item.final_url || item.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="result-title"
                          >
                            {item.title || item.url}
                            <ExternalLink size={13} />
                          </a>
                          <div className="result-meta">
                            <span>{item.domain}</span>
                            {item.document_type === 'pdf' && (
                              <span className="badge badge-pdf">
                                PDF · {item.pages_extracted || '?'}/{item.page_count || '?'}p
                              </span>
                            )}
                            {item.table_count > 0 && (
                              <span className="badge badge-ok">{item.table_count} table(s)</span>
                            )}
                            {item.two_column_pages > 0 && (
                              <span className="badge badge-neutral">2-col XY-cut</span>
                            )}
                            {item.scanned_pdf_detected && (
                              <span className="badge badge-amber">Scanned PDF (no text layer)</span>
                            )}
                            {item.render_engine && (
                              <span className="badge badge-neutral">{item.render_engine}</span>
                            )}
                            {item.hydration_extracted && (
                              <span className="badge badge-ok">
                                SPA Hydration{item.hydration_sources?.length ? ` (${item.hydration_sources.join(', ')})` : ''}
                              </span>
                            )}
                            {item.ok ? (
                              <>
                                <span>·</span>
                                <span>{item.word_count} words</span>
                                {item.links_count > 0 && (
                                  <>
                                    <span>·</span>
                                    <span>{item.links_count} links</span>
                                  </>
                                )}
                                <span>·</span>
                                <span>signal {(item.signal_ratio * 100).toFixed(1)}%</span>
                                <span>·</span>
                                <span>{item.latency_ms} ms</span>
                                {item.og_image && (
                                  <a
                                    href={item.og_image}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="badge badge-neutral"
                                  >
                                    og:image
                                  </a>
                                )}
                                {item.cache_hit && <span className="badge badge-ok">CACHE</span>}
                              </>
                            ) : item.blocked_by_bot_check ? (
                              <span className="badge badge-fail">
                                <ShieldAlert size={11} style={{ marginRight: 4, verticalAlign: '-1px' }} />
                                Bot/CAPTCHA gate detected: {item.error}
                              </span>
                            ) : (
                              <span className="badge badge-fail">{item.error}</span>
                            )}
                          </div>
                          {item.rich_snippet && <RichSnippetBar snippet={item.rich_snippet} />}
                        </div>
                        {item.ok && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() =>
                              copyText(
                                extractFormat === 'text' ? item.text : item.markdown,
                                `ext-${item.url}`
                              )
                            }
                          >
                            {copiedId === `ext-${item.url}` ? <Check size={14} /> : <Copy size={14} />}
                            Copy
                          </button>
                        )}
                      </div>
                      {item.ok && item.social_data && (
                        <SocialCardView social={item.social_data} url={item.final_url || item.url} onExtractUrl={openAndExtractUrl} />
                      )}
                      {item.ok && item.extracted_json && (
                        <div style={{ marginTop: 12 }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                            <span className="badge badge-ok">
                              Structured JSON ({item.extracted_json.fields_filled}/{item.extracted_json.fields_total} fields · {item.extracted_json.mode})
                            </span>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => copyText(JSON.stringify(item.extracted_json.data, null, 2), `json-${item.url}`)}
                            >
                              {copiedId === `json-${item.url}` ? <Check size={13} /> : <Copy size={13} />}
                              Copy JSON
                            </button>
                          </div>
                          <pre className="code-block" style={{ margin: 0 }}>
                            {JSON.stringify(item.extracted_json.data, null, 2)}
                          </pre>
                        </div>
                      )}
                      {item.ok && Array.isArray(item.tables) && item.tables.length > 0 && (
                        <PdfTablesView
                          tables={item.tables}
                          docTitle={item.title || item.domain}
                          copiedId={copiedId}
                          onCopy={copyText}
                        />
                      )}
                      {item.ok && (
                        extractFormat === 'rendered' ? (
                          <div className="markdown-preview" style={{ marginTop: 12, whiteSpace: 'normal' }}>
                            <MarkdownView content={item.markdown} />
                          </div>
                        ) : (
                          <div className="markdown-preview" style={{ marginTop: 12 }}>
                            {extractFormat === 'markdown' ? item.markdown : item.text}
                          </div>
                        )
                      )}
                    </article>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 4: BATCH & CSV WEBSETS (POST /api/batch) */}
        {activeTab === 'batch' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Exa Websets-Style Batch Research &amp; CSV Tables</h2>
                  <p className="panel-sub">
                    Discover distinct websites for any topic (or paste URLs) and extract structured
                    JSON Schema fields into a comparison table — or run up to 8 search queries in
                    parallel — with one-click RFC-4180 CSV &amp; JSON download.
                  </p>
                </div>
              </div>

              <form onSubmit={runBatch}>
                <div className="controls-row" style={{ marginTop: 0, marginBottom: 12 }}>
                  <div className="pill-group" role="group" aria-label="Batch workflow mode">
                    <button
                      id="btn-batch-webset"
                      type="button"
                      className={`pill-btn ${batchMode === 'webset' ? 'active' : ''}`}
                      onClick={() => setBatchMode('webset')}
                    >
                      Webset Table (Search/URLs → Schema CSV)
                    </button>
                    <button
                      id="btn-batch-queries"
                      type="button"
                      className={`pill-btn ${batchMode === 'queries' ? 'active' : ''}`}
                      onClick={() => setBatchMode('queries')}
                    >
                      Parallel Multi-Query (Up to 8 Queries)
                    </button>
                  </div>

                  <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                    <select
                      className="compact-select"
                      value={batchCountry}
                      onChange={(e) => setBatchCountry(e.target.value)}
                      aria-label="Batch region"
                    >
                      <option value="auto">Auto region</option>
                      <option value="id">Indonesia (ID)</option>
                      <option value="global">Global / US</option>
                    </select>
                    {batchMode === 'webset' && (
                      <select
                        className="compact-select"
                        value={batchScrapeMode}
                        onChange={(e) => setBatchScrapeMode(e.target.value)}
                        aria-label="Batch scrape mode"
                      >
                        <option value="fast">Fast HTTP + C</option>
                        <option value="camoufox">Camoufox SPA</option>
                      </select>
                    )}
                    <label className="toggle-label" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5 }}>
                      Rows: {batchLimit}
                      <input
                        type="range"
                        min={2}
                        max={8}
                        step={1}
                        value={batchLimit}
                        onChange={(e) => setBatchLimit(Number(e.target.value))}
                        style={{ width: 90 }}
                      />
                    </label>
                  </div>
                </div>

                {batchMode === 'webset' ? (
                  <>
                    <div className="controls-row" style={{ marginTop: 0, marginBottom: 10 }}>
                      <div className="pill-group" role="group" aria-label="Webset source">
                        <button
                          type="button"
                          className={`pill-btn ${batchInputSource === 'query' ? 'active' : ''}`}
                          onClick={() => setBatchInputSource('query')}
                        >
                          Discover via Search Query
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${batchInputSource === 'urls' ? 'active' : ''}`}
                          onClick={() => setBatchInputSource('urls')}
                        >
                          Extract Specific URLs
                        </button>
                      </div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {BATCH_WEBSET_PRESETS.map((bp) => (
                          <button
                            key={bp.label}
                            type="button"
                            className="chip"
                            onClick={() => {
                              if (bp.urls) {
                                setBatchInputSource('urls');
                                setBatchUrlsText(bp.urls);
                              } else {
                                setBatchInputSource('query');
                                setBatchQuery(bp.query);
                              }
                              setBatchSchemaText(bp.schema);
                            }}
                          >
                            {bp.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {batchInputSource === 'query' ? (
                      <div className="search-bar-row">
                        <input
                          id="input-batch-query"
                          type="text"
                          className="text-input"
                          value={batchQuery}
                          onChange={(e) => setBatchQuery(e.target.value)}
                          placeholder="Topic to discover & compare across distinct websites..."
                        />
                        <button
                          id="btn-run-batch"
                          type="submit"
                          className="btn btn-primary"
                          disabled={batchLoading}
                        >
                          {batchLoading ? <span className="spinner" /> : <Table2 size={15} />}
                          {batchLoading ? 'Building Table...' : 'Build Webset Table'}
                        </button>
                      </div>
                    ) : (
                      <div style={{ marginBottom: 10 }}>
                        <textarea
                          className="textarea-input"
                          style={{ minHeight: 84 }}
                          value={batchUrlsText}
                          onChange={(e) => setBatchUrlsText(e.target.value)}
                          placeholder="Paste up to 8 public https:// URLs (one per line)"
                        />
                        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 8 }}>
                          <button
                            id="btn-run-batch"
                            type="submit"
                            className="btn btn-primary"
                            disabled={batchLoading}
                          >
                            {batchLoading ? <span className="spinner" /> : <Table2 size={15} />}
                            {batchLoading ? 'Extracting Table...' : 'Extract URL Table'}
                          </button>
                        </div>
                      </div>
                    )}

                    <div className="byok-box" style={{ marginTop: 10 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                        <strong style={{ fontSize: 12.5 }}>JSON Schema Columns (extracted at $0 via Schema.org + KV)</strong>
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                          {SCHEMA_PRESETS.map((sp) => (
                            <button
                              key={sp.label}
                              type="button"
                              className="chip"
                              onClick={() => setBatchSchemaText(sp.schema)}
                            >
                              {sp.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <textarea
                        className="textarea-input"
                        style={{ marginTop: 8, minHeight: 84, fontFamily: 'var(--font-mono)', fontSize: 12 }}
                        value={batchSchemaText}
                        onChange={(e) => setBatchSchemaText(e.target.value)}
                      />
                    </div>
                  </>
                ) : (
                  <>
                    <textarea
                      id="input-batch-queries"
                      className="textarea-input"
                      style={{ minHeight: 112 }}
                      value={batchQueriesText}
                      onChange={(e) => setBatchQueriesText(e.target.value)}
                      placeholder="Enter up to 8 search queries (one per line)"
                    />
                    <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 10 }}>
                      <button
                        id="btn-run-batch"
                        type="submit"
                        className="btn btn-primary"
                        disabled={batchLoading}
                      >
                        {batchLoading ? <span className="spinner" /> : <Table2 size={15} />}
                        {batchLoading ? 'Running Parallel Batch...' : 'Run Parallel Queries'}
                      </button>
                    </div>
                  </>
                )}
              </form>
            </section>

            {batchError && (
              <div className="alert alert-error" role="alert">
                {batchError}
              </div>
            )}

            {batchData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      <strong>{batchData.succeeded}</strong>/{batchData.total} rows succeeded
                    </span>
                    <span>
                      <strong>{batchData.response_time_ms} ms</strong> total
                    </span>
                    <span className="badge badge-ok">mode: {batchData.mode}</span>
                    {batchData.search_meta && (
                      <span className="badge badge-neutral">
                        discovered in {batchData.search_meta.search_ms} ms ({batchData.search_meta.candidates_merged} merged)
                      </span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() =>
                        downloadFile(batchData.csv || '', `scoutsearch-${batchData.mode}-${Date.now()}.csv`, 'text/csv;charset=utf-8')
                      }
                    >
                      <Download size={14} />
                      Download CSV
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => copyText(batchData.csv || '', 'batch-csv')}
                    >
                      {copiedId === 'batch-csv' ? <Check size={14} /> : <Copy size={14} />}
                      Copy CSV
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        downloadFile(
                          JSON.stringify(batchData.rows || [], null, 2),
                          `scoutsearch-${batchData.mode}-${Date.now()}.json`,
                          'application/json'
                        )
                      }
                    >
                      <Braces size={14} />
                      Download JSON
                    </button>
                  </div>
                </div>

                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        {(batchData.columns || []).map((col) => (
                          <th key={col}>{col}</th>
                        ))}
                        <th>status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(batchData.rows || []).map((row, rIdx) => (
                        <tr key={row.url || row.query || rIdx}>
                          {(batchData.columns || []).map((col) => {
                            const val = row[col];
                            if ((col === 'url' || col === 'top_url') && typeof val === 'string' && val.startsWith('http')) {
                              return (
                                <td key={col} style={{ maxWidth: 200, wordBreak: 'break-all', fontSize: 12 }}>
                                  <a href={val} target="_blank" rel="noopener noreferrer">
                                    Open <ExternalLink size={11} style={{ verticalAlign: '-1px' }} />
                                  </a>
                                </td>
                              );
                            }
                            if (typeof val === 'boolean') {
                              return (
                                <td key={col}>
                                  <span className={`badge ${val ? 'badge-ok' : 'badge-neutral'}`}>
                                    {val ? 'true' : 'false'}
                                  </span>
                                </td>
                              );
                            }
                            if (Array.isArray(val)) {
                              return (
                                <td key={col} style={{ fontSize: 12.5 }}>
                                  {val
                                    .slice(0, 4)
                                    .map((x) => (typeof x === 'object' ? JSON.stringify(x) : String(x)))
                                    .join(', ') || '—'}
                                </td>
                              );
                            }
                            if (val && typeof val === 'object') {
                              return (
                                <td key={col} style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}>
                                  {JSON.stringify(val)}
                                </td>
                              );
                            }
                            return (
                              <td
                                key={col}
                                style={{
                                  maxWidth: col === 'summary' || col === 'answer' ? 320 : 200,
                                  fontSize: 12.5,
                                  fontFamily: typeof val === 'number' ? 'var(--font-mono)' : undefined,
                                }}
                              >
                                {val === null || val === undefined || val === '' ? '—' : String(val)}
                              </td>
                            );
                          })}
                          <td style={{ whiteSpace: 'nowrap' }}>
                            <span className={`badge ${row.ok ? 'badge-ok' : 'badge-fail'}`}>
                              {row.ok ? `${row.latency_ms || 0}ms` : 'err'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 3: CRAWL & MAP (Tavily /crawl & /map) */}
        {activeTab === 'crawl' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Website Crawl &amp; URL Map</h2>
                  <p className="panel-sub">
                    Discover pages across any public site via native C HTML link extraction +{' '}
                    <code>sitemap.xml</code>, rank by your instructions, and extract clean Markdown
                    in Fast or Camoufox mode.
                  </p>
                </div>
              </div>

              <form onSubmit={runCrawlOrMap}>
                <div className="form-grid">
                  <div className="field-group">
                    <label className="field-label" htmlFor="input-crawl-url">
                      Website URL
                    </label>
                    <input
                      id="input-crawl-url"
                      type="url"
                      className="text-input"
                      value={crawlUrl}
                      onChange={(e) => setCrawlUrl(e.target.value)}
                      placeholder="https://example.com"
                    />
                  </div>
                  <div className="field-group">
                    <label className="field-label" htmlFor="input-crawl-instructions">
                      Focus Instructions (optional)
                    </label>
                    <input
                      id="input-crawl-instructions"
                      type="text"
                      className="text-input"
                      value={crawlInstructions}
                      onChange={(e) => setCrawlInstructions(e.target.value)}
                      placeholder="e.g. pricing, routes, ticket prices, or FAQ"
                    />
                  </div>
                  <button
                    id="btn-run-crawl"
                    type="submit"
                    className="btn btn-primary"
                    disabled={crawlLoading}
                  >
                    {crawlLoading ? <span className="spinner" /> : <Network size={15} />}
                    {crawlLoading
                      ? crawlAction === 'map'
                        ? 'Mapping...'
                        : 'Crawling...'
                      : crawlAction === 'map'
                        ? 'Map URLs'
                        : 'Crawl Site'}
                  </button>
                </div>

                <div className="controls-row">
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                    <div className="pill-group" role="group" aria-label="Crawl or Map action">
                      <button
                        id="btn-action-crawl"
                        type="button"
                        className={`pill-btn ${crawlAction === 'crawl' ? 'active' : ''}`}
                        onClick={() => setCrawlAction('crawl')}
                      >
                        Crawl &amp; Extract
                      </button>
                      <button
                        id="btn-action-map"
                        type="button"
                        className={`pill-btn ${crawlAction === 'map' ? 'active' : ''}`}
                        onClick={() => setCrawlAction('map')}
                      >
                        Map URLs Only
                      </button>
                    </div>

                    {crawlAction === 'crawl' && (
                      <div className="pill-group" role="group" aria-label="Crawl scraper mode">
                        <button
                          type="button"
                          className={`pill-btn ${crawlEngineMode === 'fast' ? 'active' : ''}`}
                          onClick={() => setCrawlEngineMode('fast')}
                        >
                          Fast HTTP + C
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${crawlEngineMode === 'camoufox' ? 'active' : ''}`}
                          onClick={() => setCrawlEngineMode('camoufox')}
                        >
                          Camoufox Mode
                        </button>
                      </div>
                    )}
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={crawlIncludePdfs}
                        onChange={(e) => setCrawlIncludePdfs(e.target.checked)}
                      />
                      Include PDFs
                    </label>
                  </div>

                  {crawlAction === 'crawl' ? (
                    <label className="toggle-label" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5 }}>
                      Max pages: {crawlLimit}
                      <input
                        type="range"
                        min={2}
                        max={10}
                        step={1}
                        value={crawlLimit}
                        onChange={(e) => setCrawlLimit(Number(e.target.value))}
                        style={{ width: 110 }}
                      />
                    </label>
                  ) : (
                    <label className="toggle-label" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5 }}>
                      Max URLs: {mapLimit}
                      <input
                        type="range"
                        min={10}
                        max={60}
                        step={5}
                        value={mapLimit}
                        onChange={(e) => setMapLimit(Number(e.target.value))}
                        style={{ width: 110 }}
                      />
                    </label>
                  )}
                </div>
              </form>

              <div className="examples-row">
                <span className="examples-label">Examples:</span>
                {CRAWL_EXAMPLES.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    className="example-chip"
                    onClick={() => {
                      setCrawlUrl(ex.url);
                      setCrawlInstructions(ex.instructions);
                      runCrawlOrMap(null, { url: ex.url, instructions: ex.instructions, action: crawlAction });
                    }}
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
            </section>

            {crawlError && (
              <div className="alert alert-error" role="alert">
                {crawlError}
              </div>
            )}

            {/* CRAWL RESULTS */}
            {crawlData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      <strong>{crawlData.succeeded_count}</strong>/{crawlData.crawled_count} pages crawled
                    </span>
                    <span>
                      <strong>{crawlData.mapped_count}</strong> mapped
                    </span>
                    <span>
                      <strong>{crawlData.total_words}</strong> words
                    </span>
                    <span>
                      <strong>{crawlData.response_time_ms} ms</strong>
                    </span>
                    <span className={`badge ${crawlData.mode === 'camoufox' ? 'badge-amber' : 'badge-neutral'}`}>
                      {crawlData.mode}
                    </span>
                    {crawlData.sitemap_used && <span className="badge badge-ok">sitemap.xml</span>}
                    {crawlData.c_passage_ms > 0 && (
                      <span className="badge badge-amber">C synthesis {crawlData.c_passage_ms} ms</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 8 }}>
                    {crawlData.results?.length > 0 && (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() =>
                          copyText(
                            crawlData.results
                              .map((p) => `# ${p.title}\nSource: ${p.url}\n\n${p.markdown}`)
                              .join('\n\n---\n\n'),
                            'crawl-all'
                          )
                        }
                      >
                        {copiedId === 'crawl-all' ? <Check size={14} /> : <Copy size={14} />}
                        Copy All Markdown
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        handleSaveItem({
                          tool: 'crawl',
                          title: `Crawl ${crawlData.domain}: ${crawlData.instructions || crawlData.base_url}`,
                          queryText: crawlData.base_url,
                          optionsObj: { instructions: crawlData.instructions, limit: crawlLimit, mode: crawlData.mode },
                          resultCount: crawlData.succeeded_count,
                          latencyMs: crawlData.response_time_ms,
                          topSummary: crawlData.summary || `${crawlData.total_words} words across ${crawlData.succeeded_count} pages`,
                        })
                      }
                    >
                      <Bookmark size={14} />
                      Save
                    </button>
                  </div>
                </div>

                {crawlData.blocked_by_bot_check && (
                  <div className="alert alert-error" role="alert">
                    <span>
                      <ShieldAlert size={14} style={{ marginRight: 6, verticalAlign: '-2px' }} />
                      {crawlData.error || 'Target website presented an anti-bot or CAPTCHA challenge; automated bypass is not performed.'}
                    </span>
                  </div>
                )}

                {crawlData.summary && (
                  <div className="answer-box">
                    <div className="answer-label">
                      <Sparkles size={14} />
                      Cross-Page Cited Summary
                    </div>
                    <MarkdownView content={crawlData.summary} sources={crawlData.results || []} compact />
                  </div>
                )}

                <div className="result-list">
                  {(crawlData.results || []).map((page, idx) => (
                    <article key={page.url} className="result-item">
                      <div className="result-head">
                        <div>
                          <a
                            href={page.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="result-title"
                          >
                            <span>[{idx + 1}] {page.title || page.url}</span>
                            <ExternalLink size={13} />
                          </a>
                          <div className="result-meta">
                            <span>{page.url}</span>
                            <span>·</span>
                            <span>{page.word_count} words</span>
                            <span>·</span>
                            <span>{page.latency_ms} ms</span>
                            <span className="badge badge-neutral">{page.render_engine}</span>
                            {page.passage_score > 0 && (
                              <span className="badge badge-ok">relevance {page.passage_score}</span>
                            )}
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setExpandedCrawlIdx((cur) => (cur === idx ? -1 : idx))}
                          >
                            {expandedCrawlIdx === idx ? 'Hide Markdown' : 'View Markdown'}
                          </button>
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => copyText(page.markdown || '', `crawl-pg-${idx}`)}
                          >
                            {copiedId === `crawl-pg-${idx}` ? <Check size={14} /> : <Copy size={14} />}
                          </button>
                        </div>
                      </div>
                      {page.social_data ? (
                        <SocialCardView social={page.social_data} url={page.url} onExtractUrl={openAndExtractUrl} />
                      ) : (
                        (page.best_passage || page.excerpt) && (
                          <p className="result-snippet">{page.best_passage || page.excerpt}</p>
                        )
                      )}
                      {expandedCrawlIdx === idx && (
                        <div className="markdown-preview" style={{ marginTop: 12, whiteSpace: 'normal' }}>
                          <MarkdownView content={page.markdown} />
                        </div>
                      )}
                    </article>
                  ))}
                </div>
              </section>
            )}

            {/* MAP RESULTS */}
            {mapData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      <strong>{mapData.returned_count}</strong> URLs shown (of {mapData.discovered_total} discovered)
                    </span>
                    <span>
                      <strong>{mapData.response_time_ms} ms</strong>
                    </span>
                    {mapData.sitemap_used && <span className="badge badge-ok">sitemap.xml</span>}
                    {mapData.c_rank_ms > 0 && (
                      <span className="badge badge-amber">C ranked {mapData.c_rank_ms} ms</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => copyText((mapData.results || []).join('\n'), 'map-urls')}
                    >
                      {copiedId === 'map-urls' ? <Check size={14} /> : <Copy size={14} />}
                      Copy URLs
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() =>
                        handleSaveItem({
                          tool: 'map',
                          title: `Map ${mapData.domain} (${mapData.returned_count} URLs)`,
                          queryText: mapData.base_url,
                          optionsObj: { instructions: mapData.instructions, limit: mapLimit },
                          resultCount: mapData.returned_count,
                          latencyMs: mapData.response_time_ms,
                          topSummary: (mapData.results || []).slice(0, 3).join(', '),
                        })
                      }
                    >
                      <Bookmark size={14} />
                      Save
                    </button>
                  </div>
                </div>

                {mapData.blocked_by_bot_check && (
                  <div className="alert alert-error" role="alert">
                    <span>
                      <ShieldAlert size={14} style={{ marginRight: 6, verticalAlign: '-2px' }} />
                      {mapData.error || 'Target site presented an anti-bot challenge.'}
                    </span>
                  </div>
                )}

                <div className="result-list">
                  {(mapData.entries || []).map((ent) => (
                    <div key={ent.url} className="map-url-row">
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <a
                          href={ent.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="result-title"
                          style={{ fontSize: 14 }}
                        >
                          {ent.title || ent.url}
                          <ExternalLink size={12} />
                        </a>
                        <div className="result-meta">
                          <span style={{ wordBreak: 'break-all' }}>{ent.url}</span>
                          <span className="badge badge-neutral">{ent.source}</span>
                          {typeof ent.score === 'number' && (
                            <span className="badge badge-ok">score {ent.score}</span>
                          )}
                        </div>
                      </div>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => {
                            setExtractInput(ent.url);
                            setActiveTab('extract');
                          }}
                        >
                          Extract
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            setCrawlUrl(ent.url);
                            setCrawlAction('crawl');
                            runCrawlOrMap(null, { url: ent.url, action: 'crawl' });
                          }}
                        >
                          Crawl
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 4: FIND SIMILAR */}
        {activeTab === 'similar' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Find Similar Pages</h2>
                  <p className="panel-sub">
                    Paste any reference URL to extract its core concepts and discover semantically
                    related pages across the web.
                  </p>
                </div>
              </div>
              <form onSubmit={runSimilar}>
                <div className="search-bar-row">
                  <div className="input-wrap">
                    <Compass size={17} className="input-icon" />
                    <input
                      id="input-similar-url"
                      type="url"
                      className="text-input with-icon"
                      value={similarUrl}
                      onChange={(e) => setSimilarUrl(e.target.value)}
                      placeholder="https://example.com/article"
                    />
                  </div>
                  <button
                    id="btn-run-similar"
                    type="submit"
                    className="btn btn-primary"
                    disabled={similarLoading}
                  >
                    {similarLoading ? <span className="spinner" /> : <Compass size={15} />}
                    {similarLoading ? 'Discovering...' : 'Find Similar'}
                  </button>
                </div>
                <div className="controls-row">
                  <label className="toggle-label">
                    <input
                      type="checkbox"
                      checked={excludeSameDomain}
                      onChange={(e) => setExcludeSameDomain(e.target.checked)}
                    />
                    Exclude pages from the source domain
                  </label>
                </div>
              </form>
            </section>

            {similarError && (
              <div className="alert alert-error" role="alert">
                {similarError}
              </div>
            )}

            {similarData && (
              <section className="panel">
                <div className="telemetry-bar">
                  <div className="telemetry-metrics">
                    <span>
                      Source: <strong>{similarData.source?.title}</strong>
                    </span>
                    <span>
                      <strong>{similarData.result_count}</strong> similar pages
                    </span>
                    <span>
                      <strong>{similarData.response_time_ms} ms</strong>
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      handleSaveItem({
                        tool: 'similar',
                        title: `Similar to ${similarData.source?.title || similarUrl}`,
                        queryText: similarUrl,
                        optionsObj: { excludeSameDomain },
                        resultCount: similarData.result_count,
                        latencyMs: similarData.response_time_ms,
                        topSummary: `Derived keywords: ${(similarData.source?.keywords || []).join(', ')}`,
                      })
                    }
                  >
                    <Bookmark size={14} />
                    Save
                  </button>
                </div>

                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 16 }}>
                  <span className="examples-label" style={{ alignSelf: 'center' }}>
                    Extracted topics:
                  </span>
                  {(similarData.source?.keywords || []).map((kw) => (
                    <span key={kw} className="badge badge-amber">
                      {kw}
                    </span>
                  ))}
                </div>

                <div className="result-list">
                  {(similarData.results || []).map((r) => (
                    <article key={r.url} className="result-item">
                      <div className="result-head">
                        <div>
                          <a
                            href={r.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="result-title"
                          >
                            {r.title}
                            <ExternalLink size={13} />
                          </a>
                          <div className="result-meta">
                            <span>{r.domain}</span>
                            <span>·</span>
                            <span>{(r.sources || []).join(', ')}</span>
                          </div>
                        </div>
                        <span className="score-pill">sim {r.similarity_score}</span>
                      </div>
                      <p className="result-snippet">{r.snippet}</p>
                    </article>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 7: LIVE BENCHMARKS & ENGINE TELEMETRY */}
        {activeTab === 'benchmarks' && (
          <>
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">
                    <Activity size={16} style={{ marginRight: 6, verticalAlign: '-2px', color: 'var(--accent)' }} />
                    Live Engine Health &amp; Adaptive Circuit Breaker Telemetry
                  </h2>
                  <p className="panel-sub">
                    Real-time p50/p95 latencies, cache hit ratio, and per-engine adaptive cooldown
                    status from <code>GET /api/telemetry</code>. Rate-limited or failing upstream
                    engines automatically open circuits to protect cold search latency.
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={telemetryLoading}
                    onClick={fetchTelemetry}
                  >
                    <RefreshCw size={13} />
                    {telemetryLoading ? 'Refreshing...' : 'Refresh'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={resettingCircuits}
                    onClick={handleResetCircuits}
                  >
                    Reset Circuits
                  </button>
                </div>
              </div>

              {telemetry ? (
                <>
                  <div className="stat-grid">
                    <div className="stat-card">
                      <div className="stat-card-label">Total API Calls</div>
                      <div className="stat-card-val">{telemetry.total_requests ?? 0}</div>
                    </div>
                    <div className="stat-card">
                      <div className="stat-card-label">API p50 / p95</div>
                      <div className="stat-card-val">
                        {telemetry.p50_ms ?? 0} / {telemetry.p95_ms ?? 0} ms
                      </div>
                    </div>
                    <div className="stat-card">
                      <div className="stat-card-label">Cache Hit Rate</div>
                      <div className="stat-card-val" style={{ color: 'var(--accent)' }}>
                        {telemetry.cache?.hitRate ?? telemetry.cache_hit_rate ?? 0}%
                      </div>
                    </div>
                    <div className="stat-card">
                      <div className="stat-card-label">Open Circuits</div>
                      <div
                        className="stat-card-val"
                        style={{ color: (telemetry.open_circuits || 0) > 0 ? 'var(--danger)' : 'var(--accent)' }}
                      >
                        {telemetry.open_circuits ?? 0}
                      </div>
                    </div>
                    <div className="stat-card">
                      <div className="stat-card-label">Engines Tracked</div>
                      <div className="stat-card-val">{telemetry.engines_tracked ?? 0}</div>
                    </div>
                    <div className="stat-card">
                      <div className="stat-card-label">Uptime</div>
                      <div className="stat-card-val">{telemetry.uptime_s ?? 0}s</div>
                    </div>
                  </div>

                  {telemetry.engines?.length > 0 ? (
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Upstream Engine</th>
                            <th>Calls</th>
                            <th>Success</th>
                            <th>p50 / p95</th>
                            <th>429s</th>
                            <th>Circuit</th>
                            <th>Last Error</th>
                          </tr>
                        </thead>
                        <tbody>
                          {telemetry.engines.map((eng) => (
                            <tr key={eng.engine}>
                              <td style={{ fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{eng.engine}</td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>{eng.calls}</td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>{eng.success_rate}%</td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>
                                {eng.p50_ms} / {eng.p95_ms} ms
                              </td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>{eng.rate_limited}</td>
                              <td>
                                <span className={`badge ${eng.circuit_state === 'open' ? 'badge-fail' : 'badge-ok'}`}>
                                  {eng.circuit_state === 'open' ? `OPEN (${eng.cooldown_s}s)` : 'CLOSED'}
                                </span>
                              </td>
                              <td style={{ fontSize: 12, color: 'var(--ink-muted)' }}>{eng.last_error || '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div style={{ fontSize: 13, color: 'var(--ink-muted)' }}>
                      Run a search or benchmark to populate live upstream engine health metrics.
                    </div>
                  )}
                </>
              ) : (
                <div style={{ fontSize: 13, color: 'var(--ink-muted)' }}>Loading live telemetry...</div>
              )}
            </section>

            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Live End-to-End Cloud Benchmark Suite</h2>
                  <p className="panel-sub">
                    Measures live general &amp; finance web search, page extraction, multi-page site
                    crawling, C MDX snippet extraction, and cold-vs-warm cache speedup.
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    id="btn-run-bench-full"
                    type="button"
                    className="btn btn-primary"
                    disabled={benchLoading}
                    onClick={() => runBenchmark('full')}
                  >
                    {benchLoading ? <span className="spinner" /> : <Play size={15} />}
                    {benchLoading ? 'Running Live Suite...' : 'Run Full Benchmark'}
                  </button>
                  {['search', 'extract', 'crawl', 'docs', 'cache'].map((s) => (
                    <button
                      key={s}
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={benchLoading}
                      onClick={() => runBenchmark(s)}
                    >
                      {s[0].toUpperCase() + s.slice(1)} only
                    </button>
                  ))}
                </div>
              </div>

              {benchError && (
                <div className="alert alert-error" role="alert">
                  {benchError}
                </div>
              )}

              {benchReport ? (
                <>
                  <div className="kpi-grid">
                    <div className="kpi-card">
                      <div className="kpi-label">Success Rate</div>
                      <div className="kpi-value accent">
                        {benchReport.summary?.success_rate_pct ?? 0}%
                      </div>
                      <div className="kpi-note">
                        {benchReport.summary?.succeeded}/{benchReport.summary?.total_cases} cases
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Search p50 / p95</div>
                      <div className="kpi-value">
                        {benchReport.summary?.search_p50_ms || '—'} ms
                      </div>
                      <div className="kpi-note">
                        p95: {benchReport.summary?.search_p95_ms || '—'} ms (cold)
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Extract / Crawl p50</div>
                      <div className="kpi-value">
                        {benchReport.summary?.extract_p50_ms || '—'} /{' '}
                        {benchReport.summary?.crawl_p50_ms || benchReport.summary?.docs_p50_ms || '—'}
                      </div>
                      <div className="kpi-note">milliseconds (cold)</div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Relevance Score</div>
                      <div className="kpi-value accent">
                        {benchReport.summary?.avg_relevance_pct ?? 0}%
                      </div>
                      <div className="kpi-note">expected-term recall</div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Cache Speedup</div>
                      <div className="kpi-value accent">
                        {benchReport.summary?.cache_benchmark
                          ? `${benchReport.summary.cache_benchmark.memory_speedup_x}x`
                          : '—'}
                      </div>
                      <div className="kpi-note">
                        {benchReport.summary?.cache_benchmark
                          ? `cold ${benchReport.summary.cache_benchmark.cold_ms}ms → warm ${benchReport.summary.cache_benchmark.persistent_ms}ms / mem ${benchReport.summary.cache_benchmark.memory_ms}ms`
                          : 'Run Full or Cache suite'}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Run Cost</div>
                      <div className="kpi-value accent">$0.00</div>
                      <div className="kpi-note">zero API fees</div>
                    </div>
                  </div>

                  {/* Latency Bars */}
                  <h3 className="panel-title" style={{ marginBottom: 12 }}>
                    Per-Case Latency &amp; Quality ({benchReport.suite} · {formatDate(benchReport.createdAt)})
                  </h3>
                  <div className="bar-list" style={{ marginBottom: 22 }}>
                    {(benchReport.cases || []).map((c) => (
                      <div key={c.id} className="bar-row">
                        <span className="bar-label" title={c.input}>
                          {c.label}
                        </span>
                        <div className="bar-track">
                          <div
                            className={`bar-fill ${c.category}`}
                            style={{
                              width: `${Math.max(4, Math.round((c.latency_ms / maxBenchLatency) * 100))}%`,
                            }}
                          />
                        </div>
                        <span className="bar-num">{c.latency_ms} ms</span>
                        <span className={`badge ${c.ok ? 'badge-ok' : 'badge-fail'}`}>
                          {c.ok ? `${c.relevance_pct ?? 100}% rel` : 'FAIL'}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Detailed Case Table */}
                  <div className="table-wrap" style={{ marginBottom: 24 }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Case</th>
                          <th>Category</th>
                          <th>Latency</th>
                          <th>Output Quality</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(benchReport.cases || []).map((c) => (
                          <tr key={c.id}>
                            <td>
                              <strong>{c.label}</strong>
                              <div style={{ fontSize: 12, color: 'var(--ink-muted)', fontFamily: 'var(--font-mono)' }}>
                                {c.input}
                              </div>
                            </td>
                            <td>
                              <span className="badge badge-neutral">{c.category}</span>
                            </td>
                            <td style={{ fontFamily: 'var(--font-mono)' }}>{c.latency_ms} ms</td>
                            <td style={{ fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                              {c.category === 'search' &&
                                `${c.result_count ?? 0} results · ${c.unique_domains ?? 0} domains${c.images_count ? ` · ${c.images_count} images` : ''} · engines ${c.engines_ok || '—'}`}
                              {c.category === 'extract' &&
                                `${c.word_count ?? 0} words · signal ${((c.signal_ratio || 0) * 100).toFixed(1)}%`}
                              {c.category === 'crawl' &&
                                `${c.mapped_count ?? 0} mapped → ${c.crawled_count ?? 0} crawled · ${c.word_count ?? 0} words`}
                              {c.category === 'docs' &&
                                `${c.chunk_count ?? 0} snippets/chunks · ~${c.estimated_tokens ?? 0} tok · ${c.code_blocks ?? 0} code blocks`}
                              {c.category === 'cache' &&
                                `cold ${c.cold_ms}ms → persistent ${c.persistent_ms}ms (${c.speedup_x}x) → mem ${c.memory_ms}ms`}
                              {c.error && <div style={{ color: 'var(--danger)' }}>{c.error}</div>}
                            </td>
                            <td>
                              <span className={`badge ${c.ok ? 'badge-ok' : 'badge-fail'}`}>
                                {c.ok ? 'PASS' : 'FAIL'}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {/* Native C vs Pure Python CPU Speedup Table */}
                  {benchReport.summary?.c_vs_python?.workloads && (
                    <div style={{ marginBottom: 24 }}>
                      <h3 className="panel-title" style={{ marginBottom: 8 }}>
                        Native C Extension vs. Pure Python CPU Benchmark (
                        {benchReport.summary.c_vs_python.overall_speedup_x}x Overall Speedup)
                      </h3>
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>CPU Workload</th>
                              <th>Native C (_scoutcore)</th>
                              <th>Pure Python</th>
                              <th>Speedup</th>
                            </tr>
                          </thead>
                          <tbody>
                            {benchReport.summary.c_vs_python.workloads.map((w) => (
                              <tr key={w.name}>
                                <td><strong>{w.name}</strong></td>
                                <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent)', fontWeight: 600 }}>
                                  {w.c_ms} ms
                                </td>
                                <td style={{ fontFamily: 'var(--font-mono)' }}>{w.python_ms} ms</td>
                                <td>
                                  <span className="badge badge-ok">{w.speedup_x}x faster</span>
                                </td>
                              </tr>
                            ))}
                            <tr className="highlight-row">
                              <td>Total CPU Compute</td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>
                                {benchReport.summary.c_vs_python.total_c_ms} ms
                              </td>
                              <td style={{ fontFamily: 'var(--font-mono)' }}>
                                {benchReport.summary.c_vs_python.total_python_ms} ms
                              </td>
                              <td>
                                <span className="badge badge-ok">
                                  {benchReport.summary.c_vs_python.overall_speedup_x}x faster
                                </span>
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                </>
              ) : (
                <div className="empty-state">
                  <Gauge size={28} />
                  <p>Click &ldquo;Run Full Benchmark&rdquo; to test live search, extraction, site crawling, and caching.</p>
                </div>
              )}

              {/* Cost & Capability Reference Comparison */}
              {benchComparisons.length > 0 && (
                <>
                  <h3 className="panel-title" style={{ marginBottom: 8 }}>
                    Cost &amp; Feature Comparison (Published Reference Pricing)
                  </h3>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Provider</th>
                          <th>Cost / 1k Requests</th>
                          <th>API Key / Limits</th>
                          <th>Web Search</th>
                          <th>Extraction &amp; Crawl</th>
                          <th>Docs / Snippets</th>
                          <th>MCP</th>
                        </tr>
                      </thead>
                      <tbody>
                        {benchComparisons.map((row) => (
                          <tr key={row.tool} className={row.isSelf ? 'highlight-row' : ''}>
                            <td>{row.tool}</td>
                            <td style={{ fontFamily: 'var(--font-mono)' }}>{row.costPer1k}</td>
                            <td>{row.apiKeyRequired}</td>
                            <td>{row.webSearch}</td>
                            <td>{row.contentExtract}</td>
                            <td>{row.libraryDocs}</td>
                            <td>{row.mcpNative}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </section>

            {/* Persisted Benchmark Run History */}
            {benchHistory.length > 0 && (
              <section className="panel">
                <div className="panel-header">
                  <h3 className="panel-title">Recorded Benchmark Runs</h3>
                  <span className="panel-sub">{benchHistory.length} persisted runs</span>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Run Time</th>
                        <th>Suite</th>
                        <th>Pass Rate</th>
                        <th>Search p50</th>
                        <th>Relevance</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {benchHistory.map((run) => (
                        <tr key={run.runId}>
                          <td>{formatDate(run.createdAt)}</td>
                          <td>
                            <span className="badge badge-neutral">{run.suite}</span>
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>
                            {run.summary?.success_rate_pct ?? 0}%
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>
                            {run.summary?.search_p50_ms ? `${run.summary.search_p50_ms} ms` : '—'}
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>
                            {run.summary?.avg_relevance_pct ?? 0}%
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => setBenchReport(run)}
                            >
                              Inspect
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </>
        )}

        {/* TAB 8: API, MCP & PERSONAL KEYS */}
        {activeTab === 'api' && (
          <div className="two-col">
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Drop-in Tavily REST, TS/Python SDK &amp; MCP v7.1</h2>
                  <p className="panel-sub">
                    Endpoints: <code>/search</code>, <code>/social</code> (TikTok/IG),{' '}
                    <code>/research/stream</code>, <code>/batch</code>,{' '}
                    <code>/extract</code> (HTML/PDF/Social/Schema), <code>/crawl</code>, <code>/map</code>,{' '}
                    <code>/api/suggest</code>, <code>/api/telemetry</code>, and <code>/api/mcp</code> (10 tools).
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => copyText(snippets[codeLang], `code-${codeLang}`)}
                >
                  {copiedId === `code-${codeLang}` ? <Check size={14} /> : <Copy size={14} />}
                  Copy
                </button>
              </div>

              <div className="pill-group" style={{ marginBottom: 10 }}>
                {[
                  ['curl', 'cURL'],
                  ['js', 'JavaScript'],
                  ['python', 'Python'],
                  ['mcp', 'MCP Server'],
                ].map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    className={`pill-btn ${codeLang === k ? 'active' : ''}`}
                    onClick={() => setCodeLang(k)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <pre className="code-block">{snippets[codeLang]}</pre>
            </section>

            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Personal API Keys &amp; Usage Tracking</h2>
                  <p className="panel-sub">
                    Endpoints are open for direct use. Create optional personal keys to track
                    per-agent request counts.
                  </p>
                </div>
              </div>

              <form onSubmit={handleCreateKey} style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
                <input
                  id="input-key-name"
                  type="text"
                  className="text-input"
                  value={newKeyName}
                  onChange={(e) => setNewKeyName(e.target.value)}
                  placeholder="Key label (e.g. Cursor MCP, Local Agent)"
                />
                <button
                  id="btn-create-key"
                  type="submit"
                  className="btn btn-primary"
                  disabled={keysLoading}
                >
                  <KeyRound size={15} />
                  Create Key
                </button>
              </form>

              {keysError && (
                <div className="alert alert-error" role="alert">
                  {keysError}
                </div>
              )}

              {createdRawKey && (
                <div className="alert alert-info">
                  <div>
                    <strong>Copy your new API key now</strong> (shown once):
                    <div style={{ fontFamily: 'var(--font-mono)', marginTop: 4, wordBreak: 'break-all' }}>
                      {createdRawKey}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => copyText(createdRawKey, 'raw-key')}
                  >
                    {copiedId === 'raw-key' ? <Check size={14} /> : <Copy size={14} />}
                    Copy Key
                  </button>
                </div>
              )}

              {!user ? (
                <div className="empty-state">
                  <KeyRound size={24} />
                  <p>Sign in with Google to generate and manage personal API keys.</p>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginTop: 12 }}
                    onClick={ensureSignedIn}
                  >
                    Sign in with Google
                  </button>
                </div>
              ) : apiKeys.length === 0 ? (
                <div className="empty-state">
                  <p>No keys created yet. Add a label above to mint your first key.</p>
                </div>
              ) : (
                <div className="result-list">
                  {apiKeys.map((k) => (
                    <div key={k.id} className="saved-card" style={{ marginBottom: 0 }}>
                      <div className="saved-card-head">
                        <div>
                          <strong>{k.name}</strong>
                          <div className="result-meta">
                            <span>{k.keyPrefix}</span>
                            <span>·</span>
                            <span>{k.requestCount} calls</span>
                            <span>·</span>
                            <span>{formatDate(k.createdAt)}</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-danger-ghost btn-sm"
                          onClick={() => handleRevokeKey(k.id)}
                          aria-label={`Revoke ${k.name}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}
      </main>

      {/* SAVED QUERIES DRAWER */}
      {drawerOpen && (
        <div className="drawer-backdrop" onClick={() => setDrawerOpen(false)}>
          <aside className="drawer" onClick={(e) => e.stopPropagation()} aria-label="Saved Library">
            <div className="drawer-header">
              <div>
                <strong>Saved Library</strong>
                <div className="panel-sub">Synced across sessions when signed in</div>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setDrawerOpen(false)}
                aria-label="Close drawer"
              >
                <X size={18} />
              </button>
            </div>
            <div className="drawer-body">
              {!user ? (
                <div className="empty-state">
                  <Bookmark size={24} />
                  <p>Sign in with Google to access and sync your saved searches, extractions, and docs.</p>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginTop: 12 }}
                    onClick={ensureSignedIn}
                  >
                    Sign in with Google
                  </button>
                </div>
              ) : savedItems.length === 0 ? (
                <div className="empty-state">
                  <p>Nothing saved yet. Click Save after any search, extraction, or docs lookup.</p>
                </div>
              ) : (
                savedItems.map((item) => (
                  <div key={item.id} className="saved-card">
                    <div className="saved-card-head">
                      <span className="badge badge-ok">{item.tool}</span>
                      <div style={{ display: 'flex', gap: 4 }}>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => replaySaved(item)}
                          title="Re-run"
                        >
                          <RefreshCw size={13} />
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger-ghost btn-sm"
                          onClick={() => handleDeleteSaved(item.id)}
                          title="Delete"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                    <div style={{ fontWeight: 600, marginTop: 6 }}>{item.title}</div>
                    {item.topSummary && (
                      <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)', marginTop: 4 }}>
                        {item.topSummary.slice(0, 140)}
                      </div>
                    )}
                    <div className="result-meta" style={{ marginTop: 6 }}>
                      <span>{item.resultCount} items</span>
                      <span>·</span>
                      <span>{item.latencyMs} ms</span>
                      <span>·</span>
                      <span>{formatDate(item.createdAt)}</span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
