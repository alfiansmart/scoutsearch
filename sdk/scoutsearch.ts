/**
 * Zero-dependency TypeScript / ESM SDK for ScoutSearch v7.0.
 * Works natively in Node.js 18+, Deno, Bun, Cloudflare Workers, and browsers.
 */

export interface SearchOptions {
  search_depth?: 'basic' | 'advanced';
  topic?: 'auto' | 'general' | 'news' | 'finance' | 'research' | 'deep';
  time_range?: 'any' | 'day' | 'week' | 'month' | 'year';
  days?: number;
  country?: 'auto' | 'id' | 'global';
  max_results?: number;
  include_answer?: boolean;
  include_raw_content?: boolean;
  include_content?: boolean;
  include_images?: boolean;
  include_domains?: string[];
  exclude_domains?: string[];
  scrape_mode?: 'fast' | 'camoufox';
  rerank_passages?: boolean;
  use_cache?: boolean;
  history?: string[];
}

export interface SearchResultItem {
  title: string;
  url: string;
  domain: string;
  snippet: string;
  content: string;
  raw_content: string | null;
  score: number;
  sources: string[];
  published_date?: string | null;
  signals?: Record<string, number>;
  rich_snippet?: Record<string, unknown> | null;
  also_covered_by?: Array<{
    title: string;
    url: string;
    domain: string;
    sim_hamming: number;
    similarity: number;
  }>;
}

export interface SearchResponse {
  query: string;
  resolved_query?: string | null;
  followup_context?: string | null;
  parsed_operators?: Record<string, unknown> | null;
  answer: string | null;
  suggested_followups?: string[];
  instant_card?: Record<string, unknown> | null;
  knowledge_panel?: Record<string, unknown> | null;
  images?: Array<{ url: string; thumbnail: string; description: string; source: string }>;
  videos?: Array<{ title: string; url: string; embed_url: string; thumbnail: string; platform: string }>;
  results: SearchResultItem[];
  result_count: number;
  unique_domains: number;
  c_rank_ms?: number;
  c_sem_ms?: number;
  c_simhash_ms?: number;
  cache_hit: boolean;
  response_time_ms: number;
}

export interface ExtractOptions {
  max_chars?: number;
  mode?: 'fast' | 'camoufox';
  extract_depth?: 'basic' | 'advanced';
  schema?: Record<string, unknown>;
  prompt?: string;
  worker_url?: string;
  worker_key?: string;
  use_cache?: boolean;
}

export interface BatchOptions {
  mode?: 'webset' | 'queries';
  query?: string;
  urls?: string[];
  queries?: string[];
  schema?: Record<string, unknown>;
  scrape_mode?: 'fast' | 'camoufox';
  country?: 'auto' | 'id' | 'global';
  limit?: number;
  prompt?: string;
}

export interface BatchResponse {
  mode: 'webset' | 'queries';
  columns: string[];
  rows: Array<Record<string, unknown>>;
  csv: string;
  total: number;
  succeeded: number;
  response_time_ms: number;
}

export interface ResearchOptions {
  depth?: 'standard' | 'deep';
  topic?: string;
  country?: 'auto' | 'id' | 'global';
  max_sources?: number;
  subqueries?: string[];
  history?: string[];
  llm_api_key?: string;
  llm_provider?: 'gemini' | 'openai' | 'anthropic';
  llm_model?: string;
  llm_base_url?: string;
}

export interface ResearchStreamEvent {
  event: 'stage' | 'plan' | 'subquery_done' | 'source_read' | 'chunk' | 'done' | 'error' | string;
  data: Record<string, unknown>;
}

export interface SuggestResponse {
  query: string;
  suggestions: string[];
  source: string;
  cache_hit: boolean;
  latency_ms: number;
}

export class ScoutSearchError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`ScoutSearch HTTP ${status}: ${detail}`);
    this.name = 'ScoutSearchError';
    this.status = status;
    this.detail = detail;
  }
}

export interface SocialOptions {
  urls?: string | string[];
  query?: string;
  platform?: 'all' | 'tiktok' | 'instagram';
  limit?: number;
  enrich?: boolean;
  schema?: Record<string, unknown>;
  max_chars?: number;
}

export class ScoutSearchClient {
  readonly baseUrl: string;
  readonly apiKey?: string;
  readonly timeoutMs: number;

  constructor(
    baseUrl = 'https://scoutsearch.cloud.run',
    opts?: { apiKey?: string; timeoutMs?: number }
  ) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.apiKey = opts?.apiKey;
    this.timeoutMs = opts?.timeoutMs ?? 30_000;
  }

  private headers(accept = 'application/json', withJsonBody = false): Record<string, string> {
    const h: Record<string, string> = { Accept: accept };
    if (withJsonBody) h['Content-Type'] = 'application/json';
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  private async request<T>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<T> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers: this.headers('application/json', method === 'POST'),
        body: method === 'POST' ? JSON.stringify(body ?? {}) : undefined,
        signal: ctrl.signal,
      });
      if (!res.ok) {
        const text = await res.text().catch(() => '');
        throw new ScoutSearchError(res.status, text.slice(0, 400));
      }
      return (await res.json()) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  resolve(
    input: string,
    opts: { ground_top?: number; max_results?: number; max_chars?: number; use_cache?: boolean; schema?: Record<string, unknown>; prompt?: string } = {}
  ): Promise<Record<string, unknown>> {
    return this.request('POST', '/resolve', { input, ...opts });
  }

  async *resolveStream(
    input: string,
    opts: { ground_top?: number; max_results?: number; max_chars?: number; use_cache?: boolean; schema?: Record<string, unknown>; prompt?: string } = {}
  ): AsyncGenerator<{ event: string; data: Record<string, unknown> }, void, unknown> {
    const res = await fetch(`${this.baseUrl}/api/resolve/stream`, {
      method: 'POST',
      headers: this.headers('text/event-stream', true),
      body: JSON.stringify({ input, ...opts }),
    });
    if (!res.ok || !res.body) {
      const text = await res.text().catch(() => '');
      throw new ScoutSearchError(res.status, text.slice(0, 400));
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const parseBlock = (block: string) => {
      let ev = 'message';
      const dataLines: string[] = [];
      for (const line of block.split('\n')) {
        const clean = line.replace(/\r$/, '');
        if (clean.startsWith('event:')) ev = clean.slice(6).trim();
        else if (clean.startsWith('data:')) dataLines.push(clean.slice(5).trim());
      }
      if (!dataLines.length) return null;
      try {
        return { event: ev, data: JSON.parse(dataLines.join('\n')) };
      } catch {
        return null;
      }
    };
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx = buffer.indexOf('\n\n');
      while (idx !== -1) {
        const parsed = parseBlock(buffer.slice(0, idx));
        buffer = buffer.slice(idx + 2);
        if (parsed) yield parsed;
        idx = buffer.indexOf('\n\n');
      }
    }
  }

  search(query: string, opts: SearchOptions = {}): Promise<SearchResponse> {
    return this.request<SearchResponse>('POST', '/search', { query, ...opts });
  }

  suggest(query: string, opts?: { country?: string; limit?: number }): Promise<SuggestResponse> {
    const qs = new URLSearchParams({
      q: query,
      country: opts?.country ?? 'auto',
      limit: String(opts?.limit ?? 8),
    });
    return this.request<SuggestResponse>('GET', `/api/suggest?${qs.toString()}`);
  }

  telemetry(): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>('GET', '/api/telemetry');
  }

  extract(urls: string | string[], opts: ExtractOptions = {}): Promise<Record<string, unknown>> {
    return this.request('POST', '/extract', {
      urls: Array.isArray(urls) ? urls : [urls],
      ...opts,
    });
  }

  social(opts: SocialOptions): Promise<Record<string, unknown>> {
    const payload: Record<string, unknown> = { ...opts };
    if (typeof opts.urls === 'string') payload.urls = [opts.urls];
    return this.request('POST', '/social', payload);
  }

  batch(opts: BatchOptions): Promise<BatchResponse> {
    return this.request<BatchResponse>('POST', '/batch', opts);
  }

  map(url: string, opts: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    return this.request('POST', '/map', { url, ...opts });
  }

  crawl(url: string, opts: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    return this.request('POST', '/crawl', { url, ...opts });
  }

  findSimilar(url: string, maxResults = 8): Promise<Record<string, unknown>> {
    return this.request('POST', '/api/similar', { url, max_results: maxResults });
  }

  research(query: string, opts: ResearchOptions = {}): Promise<Record<string, unknown>> {
    return this.request('POST', '/research', { query, ...opts });
  }

  async *researchStream(
    query: string,
    opts: ResearchOptions = {}
  ): AsyncGenerator<ResearchStreamEvent, void, unknown> {
    const res = await fetch(`${this.baseUrl}/api/research/stream`, {
      method: 'POST',
      headers: this.headers('text/event-stream', true),
      body: JSON.stringify({ query, ...opts }),
    });
    if (!res.ok || !res.body) {
      const text = await res.text().catch(() => '');
      throw new ScoutSearchError(res.status, text.slice(0, 400));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    const parseBlock = (block: string): ResearchStreamEvent | null => {
      let ev = 'message';
      const dataLines: string[] = [];
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) ev = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return null;
      try {
        return { event: ev, data: JSON.parse(dataLines.join('\n')) };
      } catch {
        return null;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';
      for (const block of parts) {
        if (!block.trim()) continue;
        const parsed = parseBlock(block);
        if (parsed) yield parsed;
      }
    }
    if (buffer.trim()) {
      const parsed = parseBlock(buffer);
      if (parsed) yield parsed;
    }
  }
}

export default ScoutSearchClient;
