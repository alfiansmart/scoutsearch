"""Drop-in Python SDK for ScoutSearch v7.0 (100% Tavily-compatible API surface).

Zero external dependencies beyond Python's stdlib (`urllib.request`) — or use
the official `tavily-python` package directly by pointing `api_base_url` to your
ScoutSearch deployment URL:

    # Option 1: Official tavily-python drop-in
    from tavily import TavilyClient
    client = TavilyClient(
        api_key="sk_scout_free",  # optional on ScoutSearch
        api_base_url="https://scoutsearch-738759235527.asia-southeast1.run.app",
    )
    res = client.search("NVIDIA stock price", include_answer=True, include_raw_content=True)

    # Option 2: Zero-dependency ScoutSearchClient v7.0
    from sdk.scoutsearch_client import ScoutSearchClient
    scout = ScoutSearchClient("https://scoutsearch-738759235527.asia-southeast1.run.app")
    webset = scout.batch(query="open source vector databases", schema={"name": "string", "summary": "string"})
    print(webset["csv"])
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class ScoutSearchError(RuntimeError):
    """Raised when ScoutSearch returns a non-2xx HTTP response."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"ScoutSearch HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class ScoutSearchClient:
    """Tavily-compatible Python client for ScoutSearch v7.0."""

    def __init__(
        self,
        base_url: str = "https://scoutsearch.cloud.run",
        api_key: str | None = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)

    def _headers(self, accept: str = "application/json") -> dict[str, str]:
        headers = {
            "Accept": accept,
            "User-Agent": "scoutsearch-python/7.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"{self.base_url}{path}{qs}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ScoutSearchError(exc.code, body[:400]) from exc

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {**self._headers(), "Content-Type": "application/json"}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ScoutSearchError(exc.code, body[:400]) from exc

    def resolve(
        self,
        input: str,
        *,
        ground_top: int = 2,
        max_results: int = 8,
        max_chars: int = 18000,
        use_cache: bool = True,
        schema: dict[str, Any] | None = None,
        prompt: str = "",
    ) -> dict[str, Any]:
        """Universal zero-mode resolver via POST /resolve (query, URL, PDF, social, GitHub docs, or URL batch)."""
        payload: dict[str, Any] = {
            "input": input,
            "ground_top": ground_top,
            "max_results": max_results,
            "max_chars": max_chars,
            "use_cache": use_cache,
        }
        if schema:
            payload["schema"] = schema
        if prompt:
            payload["prompt"] = prompt
        return self._post("/resolve", payload)

    def resolve_stream(
        self,
        input: str,
        *,
        ground_top: int = 2,
        max_results: int = 8,
        max_chars: int = 18000,
        use_cache: bool = True,
        schema: dict[str, Any] | None = None,
        prompt: str = "",
    ):
        """Stream live (event_name, data) SSE tuples from POST /api/resolve/stream."""
        payload: dict[str, Any] = {
            "input": input,
            "ground_top": ground_top,
            "max_results": max_results,
            "max_chars": max_chars,
            "use_cache": use_cache,
        }
        if schema:
            payload["schema"] = schema
        if prompt:
            payload["prompt"] = prompt

        url = f"{self.base_url}/api/resolve/stream"
        headers = {**self._headers("text/event-stream"), "Content-Type": "application/json"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=max(self.timeout, 45.0)) as resp:
            ev_name = "message"
            data_lines: list[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        try:
                            yield ev_name, json.loads("\n".join(data_lines))
                        except Exception:
                            pass
                        ev_name = "message"
                        data_lines = []
                elif line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())

    def search(
        self,
        query: str,
        *,
        search_depth: str = "basic",
        topic: str = "auto",
        time_range: str = "any",
        days: int | None = None,
        country: str = "auto",
        max_results: int = 8,
        include_answer: bool = True,
        include_raw_content: bool = False,
        include_images: bool = False,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        scrape_mode: str = "fast",
        history: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "search_depth": search_depth,
            "topic": topic,
            "time_range": time_range,
            "country": country,
            "max_results": max_results,
            "include_answer": include_answer,
            "include_raw_content": include_raw_content,
            "include_images": include_images,
            "scrape_mode": scrape_mode,
        }
        if days is not None:
            payload["days"] = days
        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains
        if history:
            payload["history"] = list(history)
        return self._post("/search", payload)

    def suggest(self, query: str, *, country: str = "auto", limit: int = 8) -> dict[str, Any]:
        """Fast live autocomplete suggestions via GET /api/suggest."""
        return self._get("/api/suggest", {"q": query, "country": country, "limit": limit})

    def telemetry(self) -> dict[str, Any]:
        """Live engine health, p50/p95 latencies, cache hit ratio & circuit breaker state."""
        return self._get("/api/telemetry")

    def extract(
        self,
        urls: str | list[str],
        *,
        max_chars: int = 18000,
        mode: str = "fast",
        extract_depth: str = "basic",
        schema: dict[str, Any] | None = None,
        prompt: str = "",
        worker_url: str | None = None,
        worker_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "urls": [urls] if isinstance(urls, str) else list(urls),
            "max_chars": max_chars,
            "mode": mode,
            "extract_depth": extract_depth,
        }
        if schema:
            payload["schema"] = schema
        if prompt:
            payload["prompt"] = prompt
        if worker_url:
            payload["worker_url"] = worker_url
        if worker_key:
            payload["worker_key"] = worker_key
        return self._post("/extract", payload)

    def social(
        self,
        *,
        urls: str | list[str] | None = None,
        query: str | None = None,
        platform: str = "all",
        limit: int = 6,
        enrich: bool = True,
        schema: dict[str, Any] | None = None,
        max_chars: int = 12000,
    ) -> dict[str, Any]:
        """Zero-cost public TikTok & Instagram post/reel/profile scraper & social search via POST /social."""
        payload: dict[str, Any] = {
            "platform": platform,
            "limit": limit,
            "enrich": enrich,
            "max_chars": max_chars,
        }
        if urls:
            payload["urls"] = [urls] if isinstance(urls, str) else list(urls)
        if query:
            payload["query"] = query
        if schema:
            payload["schema"] = schema
        return self._post("/social", payload)

    def batch(
        self,
        *,
        query: str | None = None,
        urls: list[str] | None = None,
        queries: list[str] | None = None,
        schema: dict[str, Any] | None = None,
        mode: str | None = None,
        scrape_mode: str = "fast",
        country: str = "auto",
        limit: int = 5,
        prompt: str = "",
    ) -> dict[str, Any]:
        """Exa Websets-style multi-site table extraction or parallel multi-query batch with CSV output."""
        payload: dict[str, Any] = {
            "scrape_mode": scrape_mode,
            "country": country,
            "limit": limit,
        }
        if mode:
            payload["mode"] = mode
        if query:
            payload["query"] = query
        if urls:
            payload["urls"] = list(urls)
        if queries:
            payload["queries"] = list(queries)
        if schema:
            payload["schema"] = schema
        if prompt:
            payload["prompt"] = prompt
        return self._post("/batch", payload)

    def map(
        self,
        url: str,
        *,
        instructions: str = "",
        max_depth: int = 2,
        limit: int = 30,
        include_paths: list[str] | None = None,
        exclude_paths: list[str] | None = None,
        allow_external: bool = False,
        include_pdfs: bool = False,
    ) -> dict[str, Any]:
        return self._post(
            "/map",
            {
                "url": url,
                "instructions": instructions,
                "max_depth": max_depth,
                "limit": limit,
                "include_paths": include_paths or [],
                "exclude_paths": exclude_paths or [],
                "allow_external": allow_external,
                "include_pdfs": include_pdfs,
            },
        )

    def crawl(
        self,
        url: str,
        *,
        instructions: str = "",
        max_depth: int = 2,
        limit: int = 5,
        mode: str = "fast",
        include_pdfs: bool = False,
        max_chars_per_page: int = 10000,
    ) -> dict[str, Any]:
        return self._post(
            "/crawl",
            {
                "url": url,
                "instructions": instructions,
                "max_depth": max_depth,
                "limit": limit,
                "mode": mode,
                "include_pdfs": include_pdfs,
                "max_chars_per_page": max_chars_per_page,
            },
        )

    def research(
        self,
        query: str,
        *,
        depth: str = "standard",
        topic: str = "auto",
        country: str = "auto",
        max_sources: int = 6,
        subqueries: list[str] | None = None,
        history: list[str] | None = None,
        llm_api_key: str | None = None,
        llm_provider: str = "openai",
        llm_model: str | None = None,
        llm_base_url: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "depth": depth,
            "topic": topic,
            "country": country,
            "max_sources": max_sources,
        }
        if subqueries:
            payload["subqueries"] = subqueries
        if history:
            payload["history"] = list(history)
        if llm_api_key:
            payload["llm_api_key"] = llm_api_key
            payload["llm_provider"] = llm_provider
            if llm_model:
                payload["llm_model"] = llm_model
            if llm_base_url:
                payload["llm_base_url"] = llm_base_url
        return self._post("/research", payload)

    def research_stream(
        self,
        query: str,
        *,
        depth: str = "standard",
        topic: str = "auto",
        country: str = "auto",
        max_sources: int = 6,
        subqueries: list[str] | None = None,
        history: list[str] | None = None,
        llm_api_key: str | None = None,
        llm_provider: str = "openai",
        llm_model: str | None = None,
        llm_base_url: str | None = None,
    ):
        """Yields (event_name, parsed_data) tuples in real time from /api/research/stream."""
        payload: dict[str, Any] = {
            "query": query,
            "depth": depth,
            "topic": topic,
            "country": country,
            "max_sources": max_sources,
        }
        if subqueries:
            payload["subqueries"] = subqueries
        if history:
            payload["history"] = list(history)
        if llm_api_key:
            payload["llm_api_key"] = llm_api_key
            payload["llm_provider"] = llm_provider
            if llm_model:
                payload["llm_model"] = llm_model
            if llm_base_url:
                payload["llm_base_url"] = llm_base_url

        url = f"{self.base_url}/api/research/stream"
        headers = {**self._headers("text/event-stream"), "Content-Type": "application/json"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=max(self.timeout, 45.0)) as resp:
            ev_name = "message"
            data_lines: list[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        try:
                            yield ev_name, json.loads("\n".join(data_lines))
                        except Exception:
                            pass
                        ev_name = "message"
                        data_lines = []
                elif line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())

    def find_similar(self, url: str, *, max_results: int = 8) -> dict[str, Any]:
        return self._post("/api/similar", {"url": url, "max_results": max_results})

    def get_search_context(self, query: str, *, max_results: int = 5, max_tokens: int = 4000) -> str:
        """Tavily-compatible helper returning compact JSON context string for RAG/LangChain."""
        res = self.search(query, max_results=max_results, include_answer=False, include_raw_content=True)
        budget = max(800, int(max_tokens) * 4)
        items = []
        used = 0
        for r in res.get("results", []):
            body = (r.get("raw_content") or r.get("content") or r.get("snippet") or "")[:2400]
            if used + len(body) > budget and items:
                break
            items.append({"url": r["url"], "title": r.get("title", ""), "content": body})
            used += len(body)
        return json.dumps(items, ensure_ascii=False)
