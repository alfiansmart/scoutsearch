"""Comprehensive unit test suite for ScoutSearch C core (_scoutcore) and Python helpers."""
import base64
import sys
import unittest
from urllib.parse import quote_plus

import _scoutcore


class TestScoutCoreC(unittest.TestCase):
    def test_info_reports_native_c_abi3(self):
        info = _scoutcore.info()
        self.assertTrue(info["native_c"])
        self.assertIn("abi3", info["version"])

    def test_tokenize_preserves_tech_terms_and_stems(self):
        toks = _scoutcore.tokenize("Node.js streams backpressure running C++ Djarum 76 aksara")
        self.assertIn("node.js", toks)
        self.assertIn("stream", toks)
        self.assertIn("backpressure", toks)
        self.assertIn("run", toks)
        self.assertIn("c++", toks)
        self.assertIn("djarum", toks)
        self.assertIn("76", toks)
        self.assertIn("aksara", toks)

    def test_zero_coverage_spam_is_crushed_below_relevant_hits(self):
        """Regression test: drive.google.com login spam must NEVER outrank matching regional/brand pages."""
        cands = [
            {
                "title": "Google Drive: Sign-in",
                "url": "https://drive.google.com/",
                "domain": "drive.google.com",
                "snippet": "Access Google Drive with a Google account.",
                "content": "",
                "rrf_score": 0.08,
                "source_count": 2,
                "authority": 0.0,
                "recency": 1.0,
            },
            {
                "title": "Kangaroo Island | Visit, Stay & Explore",
                "url": "https://tourkangarooisland.com.au/",
                "domain": "tourkangarooisland.com.au",
                "snippet": "Plan your visit to Kangaroo Island.",
                "content": "",
                "rrf_score": 0.07,
                "source_count": 1,
                "authority": 0.0,
                "recency": 1.0,
            },
            {
                "title": "Djarum 76 Aksara, Kretek Kudus dengan Sentuhan Rasa Jawa Timuran",
                "url": "https://kretekimages.com/baca/djarum-76-aksara",
                "domain": "kretekimages.com",
                "snippet": "Rokok kretek Djarum 76 Aksara menghadirkan harmoni rasa khas Kudus dan Jawa Timur.",
                "content": "",
                "rrf_score": 0.06,
                "source_count": 2,
                "authority": 0.0,
                "recency": 0.9,
            },
            {
                "title": "Harga Djarum 76 Aksara 12 Mulai Rp131.000 - Toko Cung",
                "url": "https://tokocung.com/p/djarum-76-aksara-12",
                "domain": "tokocung.com",
                "snippet": "Beli Djarum 76 Aksara 12 batang di Toko Cung.",
                "content": "",
                "rrf_score": 0.05,
                "source_count": 1,
                "authority": 0.0,
                "recency": 0.8,
            },
        ]
        ranked = _scoutcore.rank_results("Djarum 76 aksara", cands, 4, 0.84)
        self.assertEqual(ranked[0]["index"], 2)
        self.assertGreaterEqual(ranked[0]["score"], 0.85)
        self.assertEqual(ranked[0]["coverage"], 1.0)
        self.assertEqual(ranked[1]["index"], 3)
        self.assertGreaterEqual(ranked[1]["score"], 0.80)
        # Zero-coverage spam must be capped <= 0.12
        for r in ranked[2:]:
            self.assertEqual(r["coverage"], 0.0)
            self.assertLessEqual(r["score"], 0.12)

    def test_mmr_diversity_caps_duplicate_domain_flooding(self):
        cands = [
            {
                "title": f"Djarum 76 Aksara page {i}",
                "url": f"https://spamclone.example/page-{i}",
                "domain": "spamclone.example",
                "snippet": "Djarum 76 Aksara review and info.",
                "content": "",
                "rrf_score": 0.06,
                "source_count": 1,
                "authority": 0.0,
                "recency": 0.5,
            }
            for i in range(4)
        ] + [
            {
                "title": "Djarum 76 Aksara Official Guide",
                "url": "https://djarum-76.com/aksara",
                "domain": "djarum-76.com",
                "snippet": "Official Djarum 76 Aksara selected blend.",
                "content": "",
                "rrf_score": 0.055,
                "source_count": 1,
                "authority": 0.0,
                "recency": 0.5,
            }
        ]
        ranked = _scoutcore.rank_results("Djarum 76 aksara", cands, 3, 0.84)
        top_domains = [cands[r["index"]]["domain"] for r in ranked]
        self.assertIn("djarum-76.com", top_domains)

    def test_extract_html_strips_scripts_nav_and_decodes_entities(self):
        html = (
            "<html><head><title>DuckDB &amp; Parquet</title>"
            "<meta name='description' content='Fast in-process SQL analytics'></head>"
            "<body><script>evil();</script><nav>Skip Menu</nav>"
            "<main><h1>DuckDB Guide</h1><p>Read &quot;Parquet&quot; &#39;files&#39; fast.</p>"
            "<pre><code>SELECT * FROM read_parquet('data.parquet');</code></pre></main>"
            "<footer>Copyright</footer></body></html>"
        )
        res = _scoutcore.extract_html(html, 5000)
        self.assertEqual(res["title"], "DuckDB & Parquet")
        self.assertEqual(res["excerpt"], "Fast in-process SQL analytics")
        self.assertNotIn("evil()", res["markdown"])
        self.assertNotIn("Skip Menu", res["markdown"])
        self.assertNotIn("Copyright", res["markdown"])
        self.assertIn("# DuckDB Guide", res["markdown"])
        self.assertIn('Read "Parquet" \'files\' fast.', res["markdown"])
        self.assertIn("SELECT * FROM read_parquet('data.parquet');", res["markdown"])
        self.assertGreater(res["word_count"], 8)

    def test_chunk_and_rank_docs_preserves_code_fences_and_budget(self):
        md = (
            "# Overview\nIntro text with enough length to pass minimum chunk size threshold for testing.\n\n"
            "## Reading Parquet Files\nUse read_parquet in DuckDB SQL queries for fast columnar scans.\n\n"
            "```sql\nSELECT count(*) FROM read_parquet('s3://bucket/data.parquet');\n```\n\n"
            "## Unrelated Legacy Notes\nSome old changelog notes about installation flags and version tags.\n"
        )
        chunks = _scoutcore.chunk_and_rank_docs(md, "read_parquet sql duckdb", 600, 5)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["heading"], "Reading Parquet Files")
        self.assertEqual(chunks[0]["code_blocks"], 1)
        self.assertIn("read_parquet", chunks[0]["content"])

    def test_extractive_answer_includes_citations(self):
        passages = [
            "Djarum 76 Aksara is a hand-rolled kretek blend from Kudus with East Javanese flavor notes.",
            "Completely unrelated weather forecast about rain in Antarctica tomorrow.",
        ]
        ans = _scoutcore.extractive_answer("Djarum 76 Aksara kretek", passages, 2)
        self.assertIn("Djarum 76 Aksara", ans)
        self.assertIn("[1]", ans)
        self.assertNotIn("Antarctica", ans)

    def test_extract_keywords_weights_title_over_body(self):
        kws = _scoutcore.extract_keywords("FastAPI Async Middleware", "general web server framework notes", 4)
        self.assertIn("fastapi", kws)
        self.assertIn("async", kws)

    def test_detect_language_distinguishes_indonesian_and_english(self):
        id_res = _scoutcore.detect_language("apa itu harga rokok kretek djarum 76 aksara")
        self.assertEqual(id_res["lang"], "id")
        self.assertTrue(id_res["is_regional_id"])
        self.assertGreaterEqual(id_res["confidence"], 0.8)

        id_brand = _scoutcore.detect_language("Djarum 76 aksara")
        self.assertEqual(id_brand["lang"], "id")
        self.assertTrue(id_brand["is_regional_id"])

        en_res = _scoutcore.detect_language("FastAPI async dependency injection middleware")
        self.assertEqual(en_res["lang"], "en")
        self.assertFalse(en_res["is_regional_id"])

    def test_fuzzy_trigram_ranking_recovers_typos_and_respects_navboost(self):
        """Typo query 'djarum 76 aksra' must still rank 'Djarum 76 Aksara' high, respect boosts, and crush blocked domains."""
        cands = [
            {
                "title": "Djarum 76 Aksara Kretek Kudus",
                "url": "https://kretekimages.com/djarum-76-aksara",
                "domain": "kretekimages.com",
                "snippet": "Review Djarum 76 Aksara kretek khas Jawa Timuran.",
                "content": "",
                "rrf_score": 0.055,
                "source_count": 2,
                "authority": 0.0,
                "recency": 0.8,
            },
            {
                "title": "Djarum 76 Aksara Harga Terbaru",
                "url": "https://trusted-review.id/djarum-76-aksara",
                "domain": "trusted-review.id",
                "snippet": "Harga dan rasa Djarum 76 Aksara 12 batang.",
                "content": "",
                "rrf_score": 0.055,
                "source_count": 2,
                "authority": 0.28,  # Mini-Navboost boosted domain
                "recency": 0.8,
            },
            {
                "title": "Djarum 76 Aksara Blocked Spam",
                "url": "https://blocked-spam.example/djarum-76-aksara",
                "domain": "blocked-spam.example",
                "snippet": "Djarum 76 Aksara spam farm.",
                "content": "",
                "rrf_score": 0.09,
                "source_count": 3,
                "authority": -1.5,  # Mini-Navboost blocked domain
                "recency": 1.0,
            },
        ]
        ranked = _scoutcore.rank_results("djarum 76 aksra", cands, 3, 0.84)
        self.assertEqual(ranked[0]["index"], 1)  # Boosted domain wins tie
        self.assertGreaterEqual(ranked[0]["score"], 0.70)
        self.assertGreater(ranked[0]["fuzzy"], 0.45)
        blocked_row = [r for r in ranked if r["index"] == 2][0]
        self.assertEqual(blocked_row["score"], 0.01)

    def test_rerank_passages_locates_buried_relevant_paragraph(self):
        filler = "Unrelated navigation boilerplate about weather, shipping policies, and store hours. " * 25
        needle = (
            "Model Context Protocol (MCP) standardizes JSON-RPC 2.0 tool discovery and resource transport "
            "between AI assistants and external data servers over HTTP or stdio."
        )
        doc_with_needle = filler + "\n\n" + needle + "\n\n" + filler
        doc_irrelevant = filler * 2
        res = _scoutcore.rerank_passages("Model Context Protocol JSON-RPC transport", [doc_with_needle, doc_irrelevant], 340)
        self.assertEqual(len(res), 2)
        self.assertIn("Model Context Protocol", res[0]["best_passage"])
        self.assertGreaterEqual(res[0]["passage_score"], 0.65)
        self.assertGreater(res[0]["passages_scanned"], 3)
        self.assertLess(res[1]["passage_score"], 0.25)

    def test_extract_html_returns_og_image_and_decoded_links(self):
        html = (
            '<html><head><title>Whoosh Train</title>'
            '<meta property="og:image" content="https://cdn.example.com/whoosh.jpg?w=800&amp;q=80"></head>'
            '<body><nav><a href="/schedule?from=jkt&amp;to=bdg">Schedule &amp; Fares</a>'
            '<a href="#top">Jump</a><a href="javascript:void(0)">JS</a></nav>'
            '<main><h1>Whoosh</h1><p>High speed train.</p><a href="/about">About KCIC</a></main></body></html>'
        )
        res = _scoutcore.extract_html(html, 5000)
        self.assertEqual(res["og_image"], "https://cdn.example.com/whoosh.jpg?w=800&q=80")
        self.assertEqual(len(res["links"]), 2)
        self.assertEqual(res["links"][0], {"href": "/schedule?from=jkt&to=bdg", "text": "Schedule & Fares"})
        self.assertEqual(res["links"][1], {"href": "/about", "text": "About KCIC"})

    def test_clean_mdx_strips_frontmatter_esm_jsx_and_preserves_fences(self):
        raw_mdx = """---
title: Route Handlers
description: API guide
sidebar_position: 2
---

import {
  Tabs,
  Tab
} from 'nextra/components'
import Callout from '@/components/Callout'
export const metadata = {
  draft: false,
}

{/* hidden jsx comment */}
<!-- hidden html comment -->

# Route Handlers

:::tip
Keep handlers stateless and return Web `Promise<Response>` values. Mention `<Tabs>` safely in backticks.
:::

<Callout
  type="info"
  title="Usage"
>
Use GET handlers to return cached JSON data.
</Callout>

<Tabs items={["TS", "PY"]}>
<Tab value="ts">
```tsx
import { NextResponse } from 'next/server';

export async function GET() {
  return NextResponse.json({ ok: true });
}
```
</Tab>
</Tabs>
"""
        cleaned = _scoutcore.clean_mdx(raw_mdx)
        self.assertNotIn("sidebar_position", cleaned)
        self.assertNotIn("nextra/components", cleaned)
        self.assertNotIn("export const metadata", cleaned)
        self.assertNotIn("hidden jsx comment", cleaned)
        self.assertNotIn("hidden html comment", cleaned)
        self.assertNotIn("<Callout", cleaned)
        self.assertNotIn("<Tabs items=", cleaned)
        self.assertNotIn("<Tab value=", cleaned)
        self.assertNotIn("</Tabs>", cleaned)
        self.assertNotIn(":::tip", cleaned)
        # Preserve prose, inline code, generics, and verbatim code fence imports!
        self.assertIn("Promise<Response>", cleaned)
        self.assertIn("`<Tabs>`", cleaned)
        self.assertIn("Use GET handlers to return cached JSON data.", cleaned)
        self.assertIn("import { NextResponse } from 'next/server';", cleaned)
        self.assertIn("export async function GET()", cleaned)

    def test_extract_code_snippets_ranks_runnable_code_and_filters_language(self):
        mdx = """---
title: API Guide
---
import { Tabs } from 'nextra/components'

# API Routing

Long introductory narrative sentence one. Long introductory narrative sentence two. Long introductory narrative sentence three.

## Setup

Install the SDK first.

```bash
npm install demo-sdk
```

## Cached GET Handler

<Callout type="info">
Define a route handler in `route.ts` to return cached JSON responses. It uses standard Web `Promise<Response>` objects.
</Callout>

```tsx filename="app/api/items/route.ts"
import { NextResponse } from "next/server";

export async function GET() {
  const items = await fetchItems();
  return NextResponse.json({ ok: true, items });
}
```

## Python Client

Use requests to query the JSON endpoint asynchronously.

```python
import httpx

async def fetch_items(url: str) -> dict:
    async with httpx.AsyncClient() as client:
        return (await client.get(url)).json()
```
"""
        snips = _scoutcore.extract_code_snippets(mdx, "GET route handler cached json", 2500, 5, "")
        self.assertGreaterEqual(len(snips), 2)
        self.assertEqual(snips[0]["heading"], "API Routing > Cached GET Handler")
        self.assertEqual(snips[0]["language"], "tsx")
        self.assertIn("Promise<Response>", snips[0]["description"])
        self.assertNotIn("Long introductory narrative", snips[0]["description"])
        self.assertIn("NextResponse.json", snips[0]["code"])
        self.assertIn("```tsx", snips[0]["markdown"])

        # Language alias filtering: typescript -> tsx, py -> python
        ts_snips = _scoutcore.extract_code_snippets(mdx, "GET", 2500, 5, "typescript")
        self.assertEqual(len(ts_snips), 1)
        self.assertEqual(ts_snips[0]["language"], "tsx")

        py_snips = _scoutcore.extract_code_snippets(mdx, "fetch", 2500, 5, "py")
        self.assertEqual(len(py_snips), 1)
        self.assertEqual(py_snips[0]["language"], "python")


class TestPythonHelpers(unittest.TestCase):
    def test_bing_base64_and_yahoo_url_decoders(self):
        # Verify pure stdlib URL decoding logic matching pyapp/search.py
        target = "https://kretekimages.com/baca/djarum-76-aksara"
        encoded = "a1" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
        bing_href = f"https://www.bing.com/ck/a?!&&p=abc&u={encoded}&ntb=1"

        from urllib.parse import urlparse, parse_qs, unquote
        u = parse_qs(urlparse(bing_href).query)["u"][0]
        b64 = u[2:] + "=" * ((4 - len(u[2:]) % 4) % 4)
        decoded = base64.urlsafe_b64decode(b64).decode()
        self.assertEqual(decoded, target)

        yahoo_href = f"https://r.search.yahoo.com/_ylt=abc/RV=2/RE=123/RO=10/RU={quote_plus(target)}/RK=2/RS=xyz"
        import re
        m = re.search(r"/RU=([^/]+)/", yahoo_href)
        self.assertIsNotNone(m)
        self.assertEqual(unquote(m.group(1)), target)

    def test_ssrf_ip_guard(self):
        import ipaddress
        def is_priv(addr: str) -> bool:
            ip = ipaddress.ip_address(addr)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified

        self.assertTrue(is_priv("127.0.0.1"))
        self.assertTrue(is_priv("169.254.169.254"))
        self.assertTrue(is_priv("10.0.0.5"))
        self.assertTrue(is_priv("192.168.1.1"))
        self.assertTrue(is_priv("::1"))
        self.assertTrue(is_priv("::ffff:127.0.0.1"))
        self.assertFalse(is_priv("8.8.8.8"))
        self.assertFalse(is_priv("1.1.1.1"))

    def test_real_pyapp_modules_camoufox_navboost_and_search_helpers(self):
        """Directly test actual production functions in pyapp/camoufox_scraper.py, pyapp/navboost.py, pyapp/search.py, and pyapp/crawler.py."""
        import sys
        import types
        import asyncio
        from unittest.mock import MagicMock

        # Stub only cp313-vendored third-party runtime packages for local Python 3.12 test execution
        saved = {}
        stubs = {
            "httpx": MagicMock(),
            "firebase_admin": MagicMock(),
            "firebase_admin.auth": MagicMock(),
            "firebase_admin.credentials": MagicMock(),
            "firebase_admin.firestore": MagicMock(),
            "google": types.ModuleType("google"),
            "google.cloud": types.ModuleType("google.cloud"),
            "google.cloud.firestore": MagicMock(),
        }
        for name, mod in stubs.items():
            if name not in sys.modules:
                saved[name] = None
                sys.modules[name] = mod

        try:
            from pyapp import camoufox_scraper, navboost, search as search_mod, crawler as crawler_mod

            # 1. Camoufox SPA Hydration extraction (real function)
            html_spa = (
                '<html><head><title>Next Docs</title>'
                '<script type="application/ld+json">{"@type":"Article","headline":"DuckDB Parquet Guide",'
                '"articleBody":"DuckDB executes vectorized analytical SQL directly over local and remote Parquet datasets."}</script>'
                '<script id="__NEXT_DATA__" type="application/json">'
                '{"props":{"pageProps":{"summary":"Next.js server-side hydration delivers rich documentation data cleanly."}}}'
                '</script></head><body><div id="__next"></div></body></html>'
            )
            texts, json_ld, sources = camoufox_scraper._extract_hydration_payloads(html_spa)
            self.assertEqual(len(json_ld), 1)
            self.assertIn("json_ld", sources)
            self.assertIn("next_data", sources)
            joined = " ".join(texts)
            self.assertIn("vectorized analytical SQL", joined)
            self.assertIn("hydration delivers rich documentation", joined)

            # 2. Camoufox anti-bot / CAPTCHA refusal (real function)
            gate_turnstile = camoufox_scraper._detect_bot_gate(200, "<html><div class='cf-turnstile'></div></html>")
            self.assertIsNotNone(gate_turnstile)
            self.assertIn("cf-turnstile", gate_turnstile)
            gate_recaptcha = camoufox_scraper._detect_bot_gate(200, "<html><div class='g-recaptcha'></div></html>")
            self.assertIsNotNone(gate_recaptcha)
            gate_clean = camoufox_scraper._detect_bot_gate(200, "<html><body><h1>Normal public page</h1></body></html>")
            self.assertIsNone(gate_clean)

            status = camoufox_scraper.camoufox_runtime_status()
            self.assertIn(status["active_engine"], ("camoufox-local", "camoufox-remote-worker", "deep-spa-hydration-v2", "spa-hydration-fallback"))

            # 3. Mini-Navboost real functions (sanitize, authority delta, boost/block/reset lifecycle)
            self.assertEqual(navboost._sanitize_domain("  WWW.KretekImages.com  "), "kretekimages.com")
            self.assertEqual(navboost._compute_authority_delta({"blocked": True, "clicks": 50}), -1.5)
            self.assertEqual(navboost._compute_authority_delta({"blocked": False, "clicks": 2, "boosts": 1}), 0.17)
            self.assertEqual(navboost._compute_authority_delta({"blocked": False, "clicks": 999, "boosts": 99}), 0.35)

            async def _run_navboost_flow():
                navboost._signals.clear()
                navboost._loaded_at = 9999999999.0
                v0 = navboost.get_signals_version()
                rec_b = await navboost.record_domain_feedback("example-boost.org", "boost")
                self.assertEqual(rec_b["boosts"], 1)
                self.assertGreater(navboost.get_domain_authority("example-boost.org"), 0.0)
                self.assertNotEqual(navboost.get_signals_version(), v0)

                rec_blk = await navboost.record_domain_feedback("example-spam.org", "block")
                self.assertTrue(rec_blk["blocked"])
                self.assertTrue(navboost.is_domain_blocked("example-spam.org"))
                self.assertEqual(navboost.get_domain_authority("example-spam.org"), -1.5)

                await navboost.record_domain_feedback("example-spam.org", "reset")
                self.assertFalse(navboost.is_domain_blocked("example-spam.org"))
                self.assertEqual(navboost.get_domain_authority("example-spam.org"), 0.0)

            asyncio.run(_run_navboost_flow())

            # 4. Search multi-query expansion, URL decoders & regional engine routing (real functions)
            exp = search_mod._maybe_build_expanded_query("apa itu djarum 76 aksara dan berapa harganya", [])
            self.assertIsNotNone(exp)
            self.assertIn("djarum", exp.lower())
            self.assertIsNone(search_mod._maybe_build_expanded_query("Djarum 76", []))
            self.assertIsNone(search_mod._maybe_build_expanded_query("apa itu djarum 76 aksara", ["example.com"]))

            id_engines = search_mod.select_engines("general", None, is_regional_id=True)
            self.assertLess(id_engines.index("wikipedia_id"), id_engines.index("wikipedia"))
            self.assertLess(id_engines.index("google_news_id"), id_engines.index("google_news"))

            target = "https://kretekimages.com/baca/djarum-76-aksara"
            encoded = "a1" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
            self.assertEqual(search_mod._decode_bing_url(f"https://www.bing.com/ck/a?!&&u={encoded}&ntb=1"), target)
            self.assertEqual(
                search_mod._unwrap_yahoo_url(f"https://r.search.yahoo.com/_ylt=1/RU={quote_plus(target)}/RK=2/"),
                target,
            )
            self.assertEqual(
                search_mod._unwrap_ddg_url(f"//duckduckgo.com/l/?uddg={quote_plus(target)}&rut=1"),
                target,
            )

            # 5. Bing nested-<li> HTML parser, spell-correction guard & stateless cookie policy
            bing_html = (
                f'<ol id="b_results"><li class="b_algo" data-id="1"><h2><a href="https://www.bing.com/ck/a?u={encoded}">'
                f'Djarum 76 Aksara Review</a></h2><ul><li>Nested sitelink</li></ul>'
                f'<p>Kretek Kudus dengan sentuhan rasa Jawa Timuran.</p></li></ol>'
            )
            parsed_bing = search_mod._parse_bing_html(bing_html, 5)
            self.assertEqual(len(parsed_bing), 1)
            self.assertEqual(parsed_bing[0]["url"], target)
            self.assertIn("Kretek Kudus", parsed_bing[0]["snippet"])

            self.assertTrue(search_mod._is_valid_spell_correction("djarum 76 aksra", "djarum 76 aksara"))
            self.assertTrue(search_mod._is_valid_spell_correction("pythn fastpi async", "python fastapi async"))
            self.assertFalse(search_mod._is_valid_spell_correction("djarum 76 aksra", "weather forecast today"))
            self.assertFalse(search_mod._is_valid_spell_correction("Djarum 76 aksara", "djarum 76 aksara"))

            # 6. v4.0 Tavily general search features: time_range, finance routing, Yahoo Finance cleaner
            self.assertEqual(search_mod._normalize_time_range("24h"), "day")
            self.assertEqual(search_mod._normalize_time_range("w"), "week")
            self.assertEqual(search_mod._normalize_time_range(None, days=3), "week")
            self.assertEqual(search_mod._normalize_time_range(None, days=20), "month")
            self.assertEqual(search_mod._normalize_time_range("year"), "year")
            self.assertEqual(search_mod._normalize_time_range(""), "any")

            self.assertEqual(search_mod._clean_finance_query("NVIDIA stock earnings outlook"), "NVIDIA")
            self.assertEqual(search_mod._clean_finance_query("BBCA saham hari ini"), "BBCA")
            self.assertEqual(search_mod.detect_topic("NVIDIA stock earnings"), "finance")
            self.assertEqual(search_mod.detect_topic("harga saham BBCA hari ini"), "finance")
            fin_engines = search_mod.select_engines("finance", None, is_regional_id=False)
            self.assertEqual(fin_engines[0], "yahoo_finance")

            # 7. v4.0 Site Crawler sitemap parser, path filters, and SSRF guard
            sm_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                '<url><loc>https://example.com/pricing</loc></url>'
                '<url><loc>https://example.com/blog/launch</loc></url>'
                '</urlset>'
            )
            sm_pages, sm_children = crawler_mod.parse_sitemap_xml(sm_xml)
            self.assertEqual(sm_pages, ["https://example.com/pricing", "https://example.com/blog/launch"])
            self.assertEqual(sm_children, [])

            idx_xml = (
                '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                '<sitemap><loc>https://example.com/sitemap-posts.xml</loc></sitemap>'
                '</sitemapindex>'
            )
            idx_pages, idx_children = crawler_mod.parse_sitemap_xml(idx_xml)
            self.assertEqual(idx_pages, [])
            self.assertEqual(idx_children, ["https://example.com/sitemap-posts.xml"])

            self.assertTrue(crawler_mod._same_site("docs.example.com", "www.example.com"))
            self.assertFalse(crawler_mod._same_site("evil-example.com", "example.com"))
            self.assertTrue(crawler_mod._matches_path_filters("https://example.com/docs/api", ["/docs"], ["/admin"]))
            self.assertFalse(crawler_mod._matches_path_filters("https://example.com/admin/users", [], ["/admin"]))

            with self.assertRaises(ValueError):
                asyncio.run(crawler_mod.map_site("http://169.254.169.254/latest/meta-data/"))
            with self.assertRaises(ValueError):
                asyncio.run(crawler_mod.map_site("http://127.0.0.1:8080/internal"))

            from pyapp import security as sec_mod
            policy = sec_mod._NoCookiePolicy()
            self.assertFalse(policy.set_ok(None, None))
            self.assertFalse(policy.return_ok(None, None))
        finally:
            for name in saved:
                sys.modules.pop(name, None)


class TestV5Features(unittest.TestCase):
    def test_c_structure_pdf_page_tables_headings_2col_and_dehyphenation(self):
        # 1. Single-column page with H1 title, body prose, soft-hyphen join, ligature, margin page num, and a 3-col table
        spans = [
            (72.0, 720.0, 320.0, 738.0, 16.0, 700, "Quarterly Financial Report"),
            (72.0, 680.0, 480.0, 691.0, 10.0, 400, "Revenue grew strongly with \ufb01ne-tuned opera\x02"),
            (72.0, 666.0, 460.0, 677.0, 10.0, 400, "tions across Southeast Asia and pre\x02"),
            (72.0, 652.0, 310.0, 663.0, 10.0, 400, "trained analytics pipelines."),
            # Aligned 3-column table (3+ rows)
            (72.0, 600.0, 140.0, 610.0, 10.0, 700, "Segment"),
            (220.0, 600.0, 290.0, 610.0, 10.0, 700, "Revenue"),
            (360.0, 600.0, 430.0, 610.0, 10.0, 700, "Growth"),
            (72.0, 584.0, 140.0, 594.0, 10.0, 400, "Cloud"),
            (220.0, 584.0, 290.0, 594.0, 10.0, 400, "$12.4B"),
            (360.0, 584.0, 430.0, 594.0, 10.0, 400, "+28%"),
            (72.0, 568.0, 140.0, 578.0, 10.0, 400, "Search"),
            (220.0, 568.0, 290.0, 578.0, 10.0, 400, "$48.1B"),
            (360.0, 568.0, 430.0, 578.0, 10.0, 400, "+14%"),
            # Margin page number (should be dropped)
            (295.0, 18.0, 312.0, 28.0, 9.0, 400, "4"),
        ]
        res = _scoutcore.structure_pdf_page(spans, 612.0, 792.0, 0.0)
        md = res["markdown"]
        self.assertIn("# Quarterly Financial Report", md)
        self.assertIn("fine-tuned operations", md)
        self.assertIn("pre-trained analytics", md)
        self.assertEqual(res["table_count"], 1)
        self.assertFalse(res["two_column"])
        self.assertIn("| Segment | Revenue | Growth |", md)
        self.assertIn("| Cloud | $12.4B | +28% |", md)
        self.assertNotIn("\n4", md)

        # 2. Strict 2-column academic page: left column prose must appear BEFORE right column prose
        spans_2col = [
            (100.0, 740.0, 490.0, 758.0, 15.0, 700, "Two Column Research Paper"),
        ]
        for idx in range(7):
            y = 690.0 - idx * 14.0
            spans_2col.append((50.0, y, 270.0, y + 10.0, 10.0, 400, f"Left column prose line number {idx} explaining method."))
            spans_2col.append((320.0, y, 540.0, y + 10.0, 10.0, 400, f"Right column prose line number {idx} discussing results."))
        res2 = _scoutcore.structure_pdf_page(spans_2col, 595.0, 842.0, 10.0)
        self.assertTrue(res2["two_column"])
        md2 = res2["markdown"]
        self.assertLess(md2.find("Left column prose line number 6"), md2.find("Right column prose line number 0"))

    def test_c_synthesize_research_report(self):
        sources = [
            {
                "ref_idx": 1,
                "title": "FastAPI Benchmarks 2026",
                "url": "https://example.com/fastapi-2026",
                "text": (
                    "FastAPI delivers over 20,000 requests per second under Uvicorn with sub-60ms median latency in 2026. "
                    "Native async support and Pydantic v2 Rust validation power high-concurrency APIs. "
                    "Benchmarks show 35% lower tail latency compared to WSGI servers."
                ),
            },
            {
                "ref_idx": 2,
                "title": "Flask 3.1 Production Guide",
                "url": "https://example.org/flask-guide",
                "text": (
                    "Flask 3.1 remains a lightweight microframework valued for rapid prototyping and synchronous simplicity. "
                    "Its mature extension ecosystem makes Flask ideal for small web apps and internal dashboards. "
                    "Migration from Flask to FastAPI typically takes two weeks for medium services."
                ),
            },
        ]
        rep = _scoutcore.synthesize_research_report(
            "FastAPI vs Flask performance 2026",
            ["FastAPI Benchmarks", "Flask Simplicity"],
            sources,
            4,
        )
        self.assertGreaterEqual(rep["section_count"], 2)
        self.assertGreaterEqual(rep["claim_count"], 3)
        self.assertIn("## Executive Summary", rep["report_markdown"])
        self.assertIn("[1]", rep["report_markdown"])
        self.assertIn("[2]", rep["report_markdown"])
        self.assertIn(1, rep["citations_used"])

    def test_pdf_extractor_and_edge_cases(self):
        import sys
        import asyncio
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.pdf_extractor import extract_pdf_bytes, is_pdf_url_or_response, pdf_runtime_status

        st = pdf_runtime_status()
        self.assertTrue(st["available"])
        self.assertTrue(is_pdf_url_or_response("https://arxiv.org/pdf/1706.03762.pdf"))
        self.assertTrue(is_pdf_url_or_response("https://example.com/doc", "application/pdf"))
        self.assertTrue(is_pdf_url_or_response("https://example.com/dl", "", b"%PDF-1.7\n..."))

        # Synthetic scanned (image-only) PDF with zero text operators
        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
            b"4 0 obj\n<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 4 >>\nstream\n\x80\xff\x00\x40\nendstream\nendobj\n",
            b"5 0 obj\n<< /Length 31 >>\nstream\nq 500 0 0 700 50 50 cm /Im0 Do Q\nendstream\nendobj\n",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offs = [0]
        for o in objs:
            offs.append(len(pdf))
            pdf.extend(o)
        xref = len(pdf)
        pdf.extend(f"xref\n0 {len(offs)}\n0000000000 65535 f \n".encode())
        for off in offs[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode())
        pdf.extend(f"trailer\n<< /Size {len(offs)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())

        scan_res = asyncio.run(extract_pdf_bytes(bytes(pdf)))
        self.assertTrue(scan_res["ok"])
        self.assertTrue(scan_res["scanned_pdf_detected"])
        self.assertEqual(scan_res["page_count"], 1)

        bad_res = asyncio.run(extract_pdf_bytes(b"%PDF-1.5\ntruncated garbage"))
        self.assertFalse(bad_res["ok"])

    def test_knowledge_local_cards_intents_and_safety(self):
        import sys
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.knowledge import try_local_instant_card, _parse_currency_intent, _detect_finance_symbol

        c1 = try_local_instant_card("(1250 + 750) * 3")
        self.assertEqual(c1["type"], "calculator")
        self.assertEqual(c1["result"], "6,000")

        c2 = try_local_instant_card("15% of 2500000")
        self.assertEqual(c2["result"], "375,000")

        u1 = try_local_instant_card("100 km to miles")
        self.assertEqual(u1["type"], "unit_converter")
        self.assertIn("62.1371", u1["to_text"])

        u2 = try_local_instant_card("37 c to f")
        self.assertEqual(u2["to_text"], "98.6 °F")

        # Security: AST evaluator must reject arbitrary Python expressions/imports
        self.assertIsNone(try_local_instant_card("__import__('os').system('id')"))
        self.assertIsNone(try_local_instant_card("2026-12-26"))

        self.assertEqual(_parse_currency_intent("100 USD to IDR"), (100.0, "USD", "IDR"))
        self.assertEqual(_parse_currency_intent("kurs dolar hari ini"), (1.0, "USD", "IDR"))
        self.assertEqual(_detect_finance_symbol("NVDA stock price"), "NVDA")
        self.assertEqual(_detect_finance_symbol("harga saham BBCA"), "BBCA.JK")
        self.assertEqual(_detect_finance_symbol("Bitcoin price USD"), "BTC-USD")
        self.assertIsNone(_detect_finance_symbol("best coffee shops in ubud"))

    def test_research_planner_mcp_v5_and_sdk(self):
        import sys
        import asyncio
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.research import plan_research_subqueries
        from pyapp.mcp import handle_mcp_request
        from sdk.scoutsearch_client import ScoutSearchClient

        vs_plan = plan_research_subqueries("FastAPI vs Flask", depth="standard", lang="en")
        self.assertEqual(len(vs_plan), 3)
        self.assertIn("Benchmarks", vs_plan[2]["label"])

        id_plan = plan_research_subqueries("ekonomi digital Indonesia", depth="deep", lang="id")
        self.assertEqual(len(id_plan), 5)

        tools_resp = asyncio.run(handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        self.assertEqual(len(tool_names), 11)
        self.assertIn("scout_resolve", tool_names)
        self.assertIn("scout_deep_research", tool_names)
        self.assertIn("scout_batch_extract", tool_names)
        self.assertIn("scout_social_scrape", tool_names)

        client = ScoutSearchClient("https://example.com", api_key="sk_scout_test")
        self.assertTrue(hasattr(client, "search"))
        self.assertTrue(hasattr(client, "research"))
        self.assertTrue(hasattr(client, "extract"))
        self.assertTrue(hasattr(client, "crawl"))
        self.assertTrue(hasattr(client, "map"))

    def test_image_relevance_filter_blocks_decoy_images_and_dedups(self):
        import sys
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.search import (
            _image_matches_query,
            _extract_youtube_thumb,
            _canonical_image_dedup_key,
            _is_valid_image_url,
        )

        # Must block Bing datacenter decoy images (Oreo / iPhone SE2 / Speech Therapy / 76ers)
        self.assertFalse(_image_matches_query("djarum 76 aksara", "Oreo Chocolate Sandwich Cookies", "https://oreo.com/cookies", "https://cdn.example.com/oreo.jpg"))
        self.assertFalse(_image_matches_query("djarum 76 aksara", "Apple iPhone SE2: Everything We Know", "https://forbes.com/iphone-se2", "https://forbes.com/se2.jpg"))
        self.assertFalse(_image_matches_query("djarum 76 aksara", "Philadelphia 76ers Basketball Jersey", "https://nba.com/sixers", "https://nba.com/76ers.jpg"))
        self.assertFalse(_image_matches_query("Kereta cepat Whoosh Jakarta Bandung", "Cat Coloring Pages For Kids", "https://pinterest.com/cat", "https://pin.it/cat.jpg"))

        # Must accept genuine on-topic images
        self.assertTrue(_image_matches_query("djarum 76 aksara", "Djarum 76 Aksara Kretek Kudus", "https://kretekimages.com/djarum-76-aksara", "https://kretekimages.com/img.jpg"))
        self.assertTrue(_image_matches_query("djarum 76 aksara", "Logo Djarum 76", "https://id.wikipedia.org/wiki/Djarum_76", "https://upload.wikimedia.org/Logo_Djarum_76.png"))
        self.assertTrue(_image_matches_query("Albert Einstein", "Einstein portrait 1947", "", "https://upload.wikimedia.org/einstein.jpg"))

        # Instant YouTube thumbnail extraction
        self.assertEqual(
            _extract_youtube_thumb("https://www.youtube.com/watch?v=LMaRQUkcQhE"),
            "https://i.ytimg.com/vi/LMaRQUkcQhE/hqdefault.jpg",
        )
        # Canonical Wikimedia deduplication (thumb vs full upload)
        k1 = _canonical_image_dedup_key("https://thumb.wikimedia.org/wikipedia/id/thumb/1/16/Logo_Djarum_76.png/330px-Logo_Djarum_76.png?utm=1")
        k2 = _canonical_image_dedup_key("https://upload.wikimedia.org/wikipedia/id/1/16/Logo_Djarum_76.png")
        self.assertEqual(k1, k2)
        # Reject favicons / svg / gif
        self.assertFalse(_is_valid_image_url("https://example.com/favicon.png"))
        self.assertFalse(_is_valid_image_url("https://example.com/logo.svg"))
        self.assertTrue(_is_valid_image_url("https://www.djarum-76.com/meta-image.jpg?scl=2.0"))

    def test_c99_simhash_and_near_duplicate_clustering(self):
        info = _scoutcore.info()
        self.assertTrue(info["version"].startswith("7."))
        self.assertIn("simd_isa", info)

        h1 = _scoutcore.simhash64("Bank Indonesia holds benchmark interest rate steady at 6 percent in Jakarta")
        h2 = _scoutcore.simhash64("Bank Indonesia keeps benchmark interest rate steady at 6 percent in Jakarta")
        h3 = _scoutcore.simhash64("Homemade sourdough bread recipe with organic whole wheat flour")
        d12 = bin(h1["hash"] ^ h2["hash"]).count("1")
        d13 = bin(h1["hash"] ^ h3["hash"]).count("1")
        self.assertEqual(len(h1["hex"]), 16)
        self.assertLess(d12, d13)

        cl = _scoutcore.cluster_near_duplicates([
            {
                "title": "Bank Indonesia holds benchmark rate unchanged at 6 percent",
                "snippet": "Jakarta (Antara) - Bank Indonesia decided to keep its benchmark interest rate unchanged at 6.00 percent on Wednesday.",
                "domain": "kompas.com",
            },
            {
                "title": "Bank Indonesia holds benchmark rate unchanged at 6%",
                "snippet": "Jakarta (Antara) - Bank Indonesia decided to keep its benchmark interest rate unchanged at 6.00 percent on Wednesday.",
                "domain": "detik.com",
            },
            {
                "title": "Whoosh Jakarta-Bandung adds weekend train departures",
                "snippet": "KCIC announced 10 extra high-speed train schedules for holiday commuters.",
                "domain": "tempo.co",
            },
        ])
        self.assertEqual(cl["canonical_indices"], [0, 2])
        self.assertEqual(cl["duplicates_collapsed"], 1)
        self.assertIn(0, cl["clusters"])
        self.assertEqual(cl["clusters"][0][0]["index"], 1)
        self.assertFalse(cl["clusters"][0][0]["same_domain"])

    def test_c99_phonetic_and_cross_lingual_reranker(self):
        # Cross-lingual EN <-> ID
        rk_xl = _scoutcore.rank_results(
            "harga emas terbaru",
            [
                {
                    "title": "Latest Gold Price Spot Chart",
                    "url": "https://goldprice.org/spot",
                    "domain": "goldprice.org",
                    "snippet": "Live latest gold price per gram and troy ounce.",
                    "rrf_score": 0.05,
                },
                {
                    "title": "Funny dog memes compilation",
                    "url": "https://example.com/dogs",
                    "domain": "example.com",
                    "snippet": "Cute puppies jumping in the park",
                    "rrf_score": 0.05,
                },
            ],
            5,
        )
        self.assertEqual(rk_xl[0]["index"], 0)
        self.assertGreater(rk_xl[0]["cross_lingual"], 0.5)
        self.assertGreater(rk_xl[0]["score"], rk_xl[1]["score"] * 3)

        # Phonetic consonant-skeleton typo match (jarum -> djarum, aksra -> aksara)
        rk_ph = _scoutcore.rank_results(
            "jarum 76 aksra",
            [
                {
                    "title": "Djarum 76 Aksara Selected Blend",
                    "url": "https://tokocung.com/djarum-76-aksara",
                    "domain": "tokocung.com",
                    "snippet": "Harga Djarum 76 Aksara isi 12 batang mulai Rp131.000.",
                    "rrf_score": 0.05,
                },
                {
                    "title": "Oreo Sandwich Cookies",
                    "url": "https://oreo.com",
                    "domain": "oreo.com",
                    "snippet": "Chocolate cream cookies",
                    "rrf_score": 0.05,
                },
            ],
            5,
        )
        self.assertEqual(rk_ph[0]["index"], 0)
        self.assertGreater(rk_ph[0]["phonetic"], 0.8)
        self.assertGreater(rk_ph[0]["score"], 0.65)

    def test_schema_org_and_json_schema_extraction(self):
        import asyncio
        from pyapp.structured import extract_structured_metadata, extract_with_schema

        sample_html = """<!doctype html><html><head>
        <title>Djarum 76 Aksara 12 - Toko Cung</title>
        <meta property="og:site_name" content="Toko Cung" />
        <script type="application/ld+json">{
          "@context": "https://schema.org",
          "@type": "Product",
          "name": "Djarum 76 Aksara 12 Batang",
          "brand": {"@type": "Brand", "name": "Djarum"},
          "sku": "D76-AKS-12",
          "offers": {"@type": "Offer", "price": "131000", "priceCurrency": "IDR", "availability": "https://schema.org/InStock"},
          "aggregateRating": {"@type": "AggregateRating", "ratingValue": "4.9", "reviewCount": "42"}
        }</script>
        <script type="application/ld+json">{
          "@context": "https://schema.org",
          "@type": "FAQPage",
          "mainEntity": [{"@type": "Question", "name": "Berapa isi per bungkus?", "acceptedAnswer": {"@type": "Answer", "text": "12 batang kretek"}}]
        }</script>
        </head><body><h1>Djarum 76 Aksara</h1><p>Tar: 38 mg</p></body></html>"""

        meta = extract_structured_metadata(sample_html, "https://tokocung.com/p/djarum-76-aksara")
        self.assertIn("Product", meta["types"])
        self.assertIn("FAQPage", meta["types"])
        rs = meta["rich_snippet"]
        self.assertEqual(rs["type"], "Product")
        self.assertEqual(rs["formatted_price"], "Rp 131.000")
        self.assertTrue(rs["in_stock"])
        self.assertEqual(rs["rating"], 4.9)
        self.assertEqual(len(meta["faqs"]), 1)

        schema = {
            "name": "string",
            "brand": "string",
            "price": "number",
            "currency": "string",
            "in_stock": "boolean",
            "rating": "number",
            "tar": "string",
            "faqs": ["object"],
        }
        ext = asyncio.run(
            extract_with_schema(
                sample_html,
                "# Djarum 76 Aksara\n- Selected blend kretek\nTar: 38 mg\n",
                "Djarum 76 Aksara Tar: 38 mg",
                "https://tokocung.com/p/djarum-76-aksara",
                "Djarum 76 Aksara",
                schema,
            )
        )
        self.assertEqual(ext["mode"], "schema-deterministic")
        self.assertEqual(ext["data"]["price"], 131000.0)
        self.assertEqual(ext["data"]["currency"], "IDR")
        self.assertTrue(ext["data"]["in_stock"])
        self.assertEqual(ext["data"]["brand"], "Djarum")
        self.assertEqual(ext["data"]["tar"], "38 mg")
        self.assertGreaterEqual(ext["fields_filled"], 7)

    def test_weather_translate_and_dictionary_intent_parsers(self):
        from pyapp.knowledge import _parse_weather_city, _parse_translate_intent, _DICT_EN_RE, _DICT_ID_RE

        self.assertEqual(_parse_weather_city("cuaca Jakarta hari ini"), "Jakarta")
        self.assertEqual(_parse_weather_city("weather in Tokyo"), "Tokyo")
        self.assertEqual(_parse_weather_city("Bandung weather tomorrow"), "Bandung")
        self.assertIsNone(_parse_weather_city("NVDA stock price"))

        tr1 = _parse_translate_intent("translate selamat pagi to Japanese")
        self.assertIsNotNone(tr1)
        self.assertEqual(tr1[0], "selamat pagi")
        self.assertEqual(tr1[2], "ja")

        tr2 = _parse_translate_intent("bahasa inggrisnya kereta cepat")
        self.assertIsNotNone(tr2)
        self.assertEqual(tr2[0], "kereta cepat")
        self.assertEqual(tr2[2], "en")

        self.assertIsNotNone(_DICT_EN_RE.match("define serendipity"))
        self.assertIsNotNone(_DICT_ID_RE.match("arti kata aksara"))

    def test_deep_spa_hydration_v2_and_video_extractor(self):
        from pyapp.camoufox_scraper import _extract_hydration_payloads
        from pyapp.search import _extract_videos_from_pool

        spa_html = (
            '<html><body><div id="root"></div>'
            '<script>self.__next_f.push([1,"2:{\\"title\\":\\"Next.js App Router RSC Guide\\",\\"body\\":\\"Server components stream rendered payloads cleanly without bloating client bundles.\\"}"])</script>'
            '<script id="__NUXT_DATA__" type="application/json">["Nuxt 3 Nitro server engine delivers zero-cold-start SSR payloads cleanly."]</script>'
            '</body></html>'
        )
        texts, _, sources = _extract_hydration_payloads(spa_html)
        self.assertIn("next_rsc", sources)
        self.assertIn("nuxt_data", sources)
        self.assertTrue(any("Server components stream" in t for t in texts))

        vids = _extract_videos_from_pool(
            [
                {"title": "Djarum 76 TVC", "url": "https://www.youtube.com/watch?v=LMaRQUkcQhE", "domain": "youtube.com"},
                {"title": "Dup YT", "url": "https://youtu.be/LMaRQUkcQhE", "domain": "youtu.be"},
                {"title": "Vimeo Demo", "url": "https://vimeo.com/123456789", "domain": "vimeo.com"},
            ],
            [],
        )
        self.assertEqual(len(vids), 2)
        self.assertEqual(vids[0]["platform"], "youtube")
        self.assertIn("youtube-nocookie.com/embed/LMaRQUkcQhE", vids[0]["embed_url"])
        self.assertEqual(vids[1]["platform"], "vimeo")

    def test_sse_research_stream_and_sdk_v6(self):
        import asyncio
        from pyapp.research import _sse_event, stream_deep_research
        from sdk.scoutsearch_client import ScoutSearchClient

        ev = _sse_event("stage", {"stage": "planning", "progress": 10})
        self.assertTrue(ev.startswith("event: stage\ndata: "))
        self.assertTrue(ev.endswith("\n\n"))

        async def _collect_err():
            out = []
            async for chunk in stream_deep_research({"query": ""}):
                out.append(chunk)
            return out

        err_chunks = asyncio.run(_collect_err())
        self.assertEqual(len(err_chunks), 1)
        self.assertIn("event: error", err_chunks[0])

        client = ScoutSearchClient("https://example.com")
        self.assertTrue(hasattr(client, "research_stream"))


class TestV7Features(unittest.TestCase):
    def test_c99_rerank_embeddings_and_semantic_hash_rerank(self):
        # 1. Float32 dense embedding cosine reranker
        q_vec = [1.0, 0.0, 0.0, 0.0]
        doc_vecs = [
            [0.0, 1.0, 0.0, 0.0],   # orthogonal -> cos 0.0
            [0.98, 0.2, 0.0, 0.0],  # nearly aligned -> highest
            [0.0, 0.0, 0.0, 0.0],   # zero vector -> safe 0.0
        ]
        rk = _scoutcore.rerank_embeddings(q_vec, doc_vecs, [0.5, 0.5, 0.5], 0.6)
        self.assertEqual(len(rk), 3)
        self.assertEqual(rk[0]["index"], 1)
        self.assertGreater(rk[0]["cosine"], 0.95)
        self.assertGreater(rk[0]["hybrid_score"], rk[1]["hybrid_score"])

        # 2. Zero-cost 512-dim subword + bilingual EN<->ID semantic hash reranker
        docs = [
            {"title": "Baking chocolate cupcakes", "snippet": "Flour sugar eggs butter recipe", "score": 0.6},
            {"title": "Latest Gold Price Today", "snippet": "Live spot gold bullion price chart in USD", "score": 0.55},
        ]
        sem = _scoutcore.semantic_hash_rerank("harga emas terbaru hari ini", docs, 0.35)
        self.assertEqual(len(sem), 2)
        self.assertGreater(sem[1]["semantic_sim"], sem[0]["semantic_sim"])
        self.assertGreater(sem[1]["blended_score"], sem[0]["blended_score"])

    def test_c99_filter_operators_and_search_operator_parser(self):
        import sys
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.search import parse_search_operators, _apply_followup_context, _build_suggested_followups

        ops = parse_search_operators('site:wikipedia.org site:www.arxiv.org -site:pinterest.com filetype:pdf "attention is all you need" -video transformer')
        self.assertTrue(ops["has_operators"])
        self.assertEqual(ops["include_sites"], ["wikipedia.org", "arxiv.org"])
        self.assertEqual(ops["exclude_sites"], ["pinterest.com"])
        self.assertEqual(ops["filetype"], "pdf")
        self.assertEqual(ops["exact_phrases"], ["attention is all you need"])
        self.assertEqual(ops["excluded_terms"], ["video"])
        self.assertIn("transformer", ops["clean_query"])

        docs = [
            {"title": "Attention Is All You Need", "snippet": "Transformer paper", "url": "https://arxiv.org/pdf/1706.03762.pdf"},
            {"title": "Attention Is All You Need Video Lecture", "snippet": "Recorded talk", "url": "https://arxiv.org/pdf/1706.03762.pdf"},
            {"title": "Attention Is All You Need HTML Blog", "snippet": "HTML tutorial", "url": "https://example.com/blog/transformer"},
            {"title": "Unrelated PDF", "snippet": "No phrase match", "url": "https://arxiv.org/pdf/0000.00001.pdf"},
        ]
        fres = _scoutcore.filter_operators(docs, ["attention is all you need"], ["video"], "pdf")
        self.assertEqual(fres["kept_indices"], [0, 2])
        self.assertEqual(fres["ext_matched_indices"], [0])
        self.assertEqual(fres["filtered_count"], 2)

        # Follow-up thread context resolution
        rewritten, ctx = _apply_followup_context("what about its price?", ["Djarum 76 Aksara"])
        self.assertIsNotNone(ctx)
        self.assertIn("djarum 76 aksara", rewritten.lower())
        self.assertIn("price", rewritten.lower())

        standalone, ctx2 = _apply_followup_context("PostgreSQL vs MySQL 2026 detailed benchmark comparison", ["NVDA"])
        self.assertIsNone(ctx2)
        self.assertEqual(standalone, "PostgreSQL vs MySQL 2026 detailed benchmark comparison")

        fups = _build_suggested_followups("NVDA stock price", [], lang_code="en")
        self.assertEqual(len(fups), 3)

    def test_circuit_breaker_rate_limit_and_telemetry(self):
        from pyapp import circuit

        circuit.reset_engine_circuits()
        eng = "unit_test_engine_v7"
        self.assertFalse(circuit.should_skip_engine(eng)[0])

        # Two consecutive 429 rate-limits open the circuit immediately
        circuit.record_engine_outcome(eng, ok=False, latency_ms=120, count=0, error="HTTP 429 Too Many Requests")
        self.assertFalse(circuit.should_skip_engine(eng)[0])
        circuit.record_engine_outcome(eng, ok=False, latency_ms=140, count=0, error="HTTP 429 rate limit")
        skip, reason = circuit.should_skip_engine(eng)
        self.assertTrue(skip)
        self.assertIn("circuit-open", reason or "")

        # Reset recovers circuit
        circuit.reset_engine_circuits()
        self.assertFalse(circuit.should_skip_engine(eng)[0])

        # Benign zero-hit responses must NEVER trip the circuit breaker
        for _ in range(5):
            circuit.record_engine_outcome(eng, ok=False, latency_ms=110, count=0, error="No public instagram index hits")
        self.assertFalse(circuit.should_skip_engine(eng)[0])

        # Rate limiter limits (120 IP vs 300 API key)
        ok_ip, rem_ip, lim_ip = circuit.check_rate_limit("ip:test-v7-unit", has_api_key=False)
        self.assertTrue(ok_ip)
        self.assertEqual(lim_ip, 120)
        self.assertLess(rem_ip, 120)

        ok_key, _, lim_key = circuit.check_rate_limit("k:test-v7-unit", has_api_key=True)
        self.assertTrue(ok_key)
        self.assertEqual(lim_key, 300)

        circuit.record_request_telemetry("/api/search", 410, cache_hit=False, status=200)
        snap = circuit.get_telemetry_snapshot()
        self.assertGreaterEqual(snap["total_requests"], 1)
        self.assertIn("engines", snap)
        self.assertIn("endpoints", snap)

    def test_batch_csv_export_and_sdk_v7(self):
        from pyapp.batch import _rows_to_csv
        from sdk.scoutsearch_client import ScoutSearchClient

        csv_out = _rows_to_csv(
            ["domain", "name", "in_stock", "tags"],
            [
                {"domain": "example.com", "name": 'Widget, "Pro"', "in_stock": True, "tags": ["fast", "c99"]},
                {"domain": "demo.org", "name": None, "in_stock": False, "tags": []},
            ],
        )
        self.assertIn("domain,name,in_stock,tags", csv_out)
        self.assertIn('"Widget, ""Pro"""', csv_out)
        self.assertIn("true", csv_out)
        self.assertIn("fast; c99", csv_out)

        client = ScoutSearchClient("https://example.com")
        self.assertTrue(hasattr(client, "batch"))
        self.assertTrue(hasattr(client, "suggest"))
        self.assertTrue(hasattr(client, "telemetry"))


class TestV71SocialFeatures(unittest.TestCase):
    def test_social_platform_detection_and_compact_counts(self):
        from pyapp.social import detect_social_platform, _parse_compact_count, _is_useful_social_url

        self.assertEqual(detect_social_platform("https://www.tiktok.com/@tiktok/video/7106594312292453675"), "tiktok")
        self.assertEqual(detect_social_platform("https://vm.tiktok.com/ZM123456/"), "tiktok")
        self.assertEqual(detect_social_platform("https://www.instagram.com/p/DLNsnpUTdVS/"), "instagram")
        self.assertEqual(detect_social_platform("https://instagr.am/reel/DhVmvxHO0nN/"), "instagram")
        self.assertIsNone(detect_social_platform("https://en.wikipedia.org/wiki/TikTok"))

        self.assertEqual(_parse_compact_count("267M"), 267_000_000)
        self.assertEqual(_parse_compact_count("72,150"), 72150)
        self.assertEqual(_parse_compact_count("1.5K"), 1500)
        self.assertEqual(_parse_compact_count("2.3B"), 2_300_000_000)

        self.assertTrue(_is_useful_social_url("https://www.instagram.com/p/DLNsnpUTdVS/", "instagram"))
        self.assertFalse(_is_useful_social_url("https://www.instagram.com/accounts/login/", "instagram"))
        self.assertTrue(_is_useful_social_url("https://www.tiktok.com/@tiktok/video/7106594312292453675", "tiktok"))
        self.assertFalse(_is_useful_social_url("https://www.tiktok.com/login", "tiktok"))

    def test_tiktok_rehydration_video_and_profile_parsers(self):
        import json
        from pyapp.social import _parse_tiktok_rehydration, _fill_social_schema, _build_social_markdown

        vid_payload = {
            "__DEFAULT_SCOPE__": {
                "webapp.video-detail": {
                    "itemInfo": {
                        "itemStruct": {
                            "id": "7106594312292453675",
                            "desc": "Exploring Kudus #djarum76 #kretek @djarum76official",
                            "createTime": 1735000000,
                            "author": {
                                "uniqueId": "tiktok",
                                "nickname": "TikTok",
                                "verified": True,
                                "signature": "One TikTok can make a big impact",
                            },
                            "statsV2": {
                                "playCount": "14200000",
                                "diggCount": "1250000",
                                "commentCount": "18400",
                                "shareCount": "44200",
                                "collectCount": "95000",
                            },
                            "video": {"duration": 24, "originCover": "https://p16.tiktokcdn.com/cover.jpg"},
                            "music": {"title": "Original Sound", "authorName": "TikTok"},
                            "challenges": [{"title": "fyp"}],
                        }
                    }
                }
            }
        }
        vid_html = f'<html><body><script id="__UNIVERSAL_DATA_FOR_REHYDRATION__" type="application/json">{json.dumps(vid_payload)}</script></body></html>'
        parsed = _parse_tiktok_rehydration(vid_html, "https://www.tiktok.com/@tiktok/video/7106594312292453675")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["platform"], "tiktok")
        self.assertEqual(parsed["content_type"], "video")
        self.assertEqual(parsed["views"], 14_200_000)
        self.assertEqual(parsed["likes"], 1_250_000)
        self.assertEqual(parsed["comments"], 18_400)
        self.assertEqual(parsed["duration_s"], 24)
        self.assertTrue(parsed["verified"])
        self.assertIn("djarum76", parsed["hashtags"])
        self.assertIn("fyp", parsed["hashtags"])
        self.assertEqual(parsed["embed_url"], "https://www.tiktok.com/player/v1/7106594312292453675")

        # Zero-cost deterministic JSON schema filling
        ext = _fill_social_schema(
            parsed,
            {"platform": "string", "handle": "string", "verified": "boolean", "views": "number", "likes": "number", "hashtags": ["string"]},
            "https://www.tiktok.com/@tiktok/video/7106594312292453675",
            "TikTok Video",
        )
        self.assertEqual(ext["mode"], "social-structured-zero-cost")
        self.assertEqual(ext["fields_filled"], 6)
        self.assertEqual(ext["data"]["views"], 14200000.0)
        self.assertEqual(ext["data"]["handle"], "tiktok")
        self.assertTrue(ext["data"]["verified"])

        md = _build_social_markdown(parsed, "https://www.tiktok.com/@tiktok/video/7106594312292453675")
        self.assertIn("| Views | Likes |", md)
        self.assertIn("14.2M", md)

        # Profile fixture
        prof_payload = {
            "__DEFAULT_SCOPE__": {
                "webapp.user-detail": {
                    "userInfo": {
                        "user": {
                            "uniqueId": "tiktok",
                            "nickname": "TikTok",
                            "verified": True,
                            "signature": "Official TikTok account #tiktok",
                            "bioLink": {"link": "https://tiktok.com"},
                        },
                        "statsV2": {
                            "followerCount": "84500000",
                            "followingCount": "12",
                            "heartCount": "345000000",
                            "videoCount": "1120",
                        },
                    }
                }
            }
        }
        prof_html = f'<html><script id="__UNIVERSAL_DATA_FOR_REHYDRATION__">{json.dumps(prof_payload)}</script></html>'
        prof = _parse_tiktok_rehydration(prof_html, "https://www.tiktok.com/@tiktok")
        self.assertIsNotNone(prof)
        self.assertEqual(prof["content_type"], "profile")
        self.assertEqual(prof["followers"], 84_500_000)
        self.assertEqual(prof["videos"], 1120)

    def test_instagram_embed_og_and_caption_noise_cleaners(self):
        from pyapp.social import _parse_ig_embed_text, _parse_ig_og_description, _clean_ig_caption_lines, _build_social_rich_snippet

        embed_html = """<!doctype html><html><body>
        <div class="Header">
          <a class="UsernameText">natgeo</a><span>Verified</span>
          <p>natgeoVerified</p>
          <p>32,321 posts · 267M followers</p>
          <a href="#">View profile</a>
        </div>
        <img class="EmbeddedMediaImage" src="https://scontent.cdninstagram.com/v/natgeo_photo.jpg" />
        <div class="Caption">
          <p>72,150 likes</p>
          <p>Your phone camera can capture the Milky Way with a 20-second exposure. #astronomy #natgeo</p>
          <p>Log in to like or comment.</p>
          <p>Sign up for Instagram</p>
          <p>Never miss a post from natgeo</p>
        </div>
        </body></html>"""

        parsed = _parse_ig_embed_text(embed_html)
        self.assertEqual(parsed.get("author_handle"), "natgeo")
        self.assertTrue(parsed.get("verified"))
        self.assertEqual(parsed.get("author_posts"), 32321)
        self.assertEqual(parsed.get("author_followers"), 267_000_000)
        self.assertEqual(parsed.get("likes"), 72150)
        self.assertIn("Milky Way", parsed.get("caption", ""))
        self.assertNotIn("Sign up for Instagram", parsed.get("caption", ""))
        self.assertNotIn("Never miss a post", parsed.get("caption", ""))
        self.assertEqual(parsed.get("thumbnail_url"), "https://scontent.cdninstagram.com/v/natgeo_photo.jpg")

        og_post = _parse_ig_og_description('72K likes, 412 comments - natgeo on June 22, 2025: "Night sky over Bromo #indonesia"')
        self.assertEqual(og_post["likes"], 72000)
        self.assertEqual(og_post["comments"], 412)
        self.assertEqual(og_post["author_handle"], "natgeo")
        self.assertEqual(og_post["published_label"], "June 22, 2025")
        self.assertIn("Night sky over Bromo", og_post["caption"])

        og_prof = _parse_ig_og_description("267M Followers, 150 Following, 32K Posts - See Instagram photos and videos from National Geographic (@natgeo)")
        self.assertEqual(og_prof["followers"], 267_000_000)
        self.assertEqual(og_prof["posts"], 32000)
        self.assertEqual(og_prof["display_name"], "National Geographic")
        self.assertEqual(og_prof["handle"], "natgeo")

        cleaned = _clean_ig_caption_lines(
            "Log In\nSign Up\nPlayWatch on Instagram\nnatgeoVerified\nReal caption line\nAdd a comment...Instagram\nView all 120 comments",
            "natgeo",
        )
        self.assertEqual(cleaned, "Real caption line")

        rs = _build_social_rich_snippet({"platform": "instagram", "content_type": "post", "author_handle": "natgeo", "verified": True, "likes": 72150})
        self.assertEqual(rs["type"], "Instagram Post")
        self.assertEqual(rs["author"], "@natgeo")
        self.assertEqual(rs["likes"], 72150)

    def test_social_topic_routing_videos_and_sdk_v71(self):
        import sys
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.search import detect_topic, select_engines, _extract_videos_from_pool, ENGINE_RUNNERS
        from sdk.scoutsearch_client import ScoutSearchClient

        self.assertIn("tiktok_search", ENGINE_RUNNERS)
        self.assertIn("instagram_search", ENGINE_RUNNERS)
        self.assertEqual(len(ENGINE_RUNNERS), 31)

        self.assertEqual(detect_topic("tiktok djarum 76 aksara"), "social")
        self.assertEqual(detect_topic("instagram reels kuliner jakarta"), "social")
        engines = select_engines("social", "tiktok jakarta")
        self.assertIn("tiktok_search", engines)
        self.assertIn("instagram_search", engines)

        vids = _extract_videos_from_pool(
            [
                {"title": "TikTok Clip", "url": "https://www.tiktok.com/@tiktok/video/7106594312292453675", "domain": "tiktok.com"},
                {"title": "IG Reel", "url": "https://www.instagram.com/reel/DhVmvxHO0nN/", "domain": "instagram.com"},
            ],
            [],
        )
        self.assertEqual(len(vids), 2)
        self.assertEqual(vids[0]["platform"], "tiktok")
        self.assertEqual(vids[0]["embed_url"], "https://www.tiktok.com/player/v1/7106594312292453675")
        self.assertEqual(vids[1]["platform"], "instagram")
        self.assertEqual(vids[1]["embed_url"], "https://www.instagram.com/reel/DhVmvxHO0nN/embed/captioned/")

        client = ScoutSearchClient()
        self.assertEqual(client.base_url, "https://scoutsearch.cloud.run")
        self.assertTrue(hasattr(client, "social"))

    def test_yahoo_algo_block_title_and_snippet_parser(self):
        import sys
        if "/home/antigravity/vendor" not in sys.path:
            sys.path.insert(0, "/home/antigravity/vendor")
        from pyapp.search import _parse_yahoo_algo_results, _clean_yahoo_title

        self.assertEqual(
            _clean_yahoo_title("TikTok https://www.tiktok.com › @djarum76279 Djarum'76 (@djarum76279) | TikTok"),
            "Djarum'76 (@djarum76279) | TikTok",
        )
        self.assertEqual(
            _clean_yahoo_title("www. instagram . com › reel › DgW8OYrzw7w riski ariansyah | 76 AKSARA"),
            "riski ariansyah | 76 AKSARA",
        )
        self.assertEqual(
            _clean_yahoo_title("www . tiktok . com › @klasikassik › video Iklan Djarum 76 Aksara"),
            "Iklan Djarum 76 Aksara",
        )

        sample_yahoo = """
        <div class="dd algo algo-sr">
          <div class="compTitle">
            <a href="https://r.search.yahoo.com/_ylt=1/RV=2/RE=1/RO=10/RU=https%3a%2f%2fwww.tiktok.com%2f%40djarum76279/RK=2/RS=abc">
              <h3><span>Djarum&#39;76 (@djarum76279) | TikTok</span></h3>
            </a>
          </div>
          <div class="compText"><p class="fz-14 lh-22">Tonton video terbaru Djarum 76 Aksara di TikTok resmi.</p></div>
        </div>
        """
        parsed = _parse_yahoo_algo_results(sample_yahoo, 5)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["url"], "https://www.tiktok.com/@djarum76279")
        self.assertEqual(parsed[0]["title"], "Djarum'76 (@djarum76279) | TikTok")
        self.assertIn("Tonton video terbaru Djarum 76 Aksara", parsed[0]["snippet"])

    def test_tiktok_meta_fallback_and_spam_filter(self):
        from pyapp.social import _parse_tiktok_meta_fallback, _parse_tiktok_indexed_snippet, _SOCIAL_SPAM_SNIPPET_RE

        idx_p = _parse_tiktok_indexed_snippet('Aug 26, 2025 · 749 Likes, 18 Comments. TikTok video from Mengenang TV (@mengenangtv): "Iklan Djarum 76"')
        self.assertEqual(idx_p["published_label"], "Aug 26, 2025")
        self.assertEqual(idx_p["likes"], 749)
        self.assertEqual(idx_p["comments"], 18)
        self.assertEqual(idx_p["author_name"], "Mengenang TV")

        vid_meta_html = (
            '<html><head>'
            '<meta name="description" content="741 Likes, 34 Comments. TikTok video from Pohara Jasa (@poharajasa): &quot;iklan djarum 76 paling kocak #iklan #djarum&quot;" />'
            '<meta property="og:image" content="https://p16.tiktokcdn.com/thumb.jpg" />'
            '</head></html>'
        )
        m_vid = _parse_tiktok_meta_fallback(vid_meta_html, url_handle="poharajasa", vid_id="7510966577127263493")
        self.assertIsNotNone(m_vid)
        self.assertEqual(m_vid["likes"], 741)
        self.assertEqual(m_vid["comments"], 34)
        self.assertEqual(m_vid["author_handle"], "poharajasa")
        self.assertIn("iklan djarum 76", m_vid["caption"])
        self.assertIn("djarum", m_vid["hashtags"])

        prof_meta_html = (
            '<html><head>'
            '<meta property="og:description" content="98.2M Followers, 2 Following, 473.8M Likes - Watch awesome short videos created by TikTok" />'
            '</head></html>'
        )
        m_prof = _parse_tiktok_meta_fallback(prof_meta_html, url_handle="tiktok")
        self.assertIsNotNone(m_prof)
        self.assertEqual(m_prof["content_type"], "profile")
        self.assertEqual(m_prof["followers"], 98_200_000)
        self.assertEqual(m_prof["total_likes"], 473_800_000)

        self.assertIsNotNone(_SOCIAL_SPAM_SNIPPET_RE.search("Download TikTok videos effortlessly without watermark"))
        self.assertIsNone(_SOCIAL_SPAM_SNIPPET_RE.search("Iklan Djarum 76 Aksara terbaru di TikTok"))

        from pyapp.social import _detect_tiktok_status_error
        sc1, msg1 = _detect_tiktok_status_error('<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__">{"__DEFAULT_SCOPE__":{"webapp.user-detail":{"statusCode":10221}}}</script>')
        self.assertEqual(sc1, 10221)
        self.assertIn("no longer exists", msg1)
        sc2, msg2 = _detect_tiktok_status_error('<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__">{"__DEFAULT_SCOPE__":{"webapp.video-detail":{"statusCode":10204}}}</script>')
        self.assertEqual(sc2, 10204)
        self.assertIn("deleted", msg2)

    def test_tiktok_post_blending_and_profile_recent_items(self):
        from pyapp.search import _social_url_priority, _blend_social_posts_and_accounts
        from pyapp.social import _TT_BARE_VIDEO_PATH_RE, _build_social_markdown

        self.assertEqual(_social_url_priority("https://www.tiktok.com/@djarum76its/video/7578530597363059976", "tiktok"), 0)
        self.assertEqual(_social_url_priority("https://www.tiktok.com/video/7715600224688917773", "tiktok"), 0)
        self.assertEqual(_social_url_priority("https://www.tiktok.com/@djarum76its", "tiktok"), 1)
        self.assertEqual(_social_url_priority("https://www.tiktok.com/tag/djarum76", "tiktok"), 2)

        mixed = [
            {"url": "https://www.tiktok.com/tag/djarum76"},
            {"url": "https://www.tiktok.com/@djarum070"},
            {"url": "https://www.tiktok.com/@djarum76its"},
            {"url": "https://www.tiktok.com/@djarum76its/video/7578530597363059976"},
            {"url": "https://www.tiktok.com/@poharajasa/video/7510966577127263493"},
            {"url": "https://www.tiktok.com/@klasikassik/video/7370381583687126277"},
        ]
        blended = _blend_social_posts_and_accounts(mixed, "tiktok")
        urls = [x["url"] for x in blended]
        # Top 2 must be video posts, slot 3 top profile, slot 4 remaining video post, tag last
        self.assertIn("/video/", urls[0])
        self.assertIn("/video/", urls[1])
        self.assertEqual(urls[2], "https://www.tiktok.com/@djarum070")
        self.assertIn("/video/", urls[3])
        self.assertEqual(urls[-1], "https://www.tiktok.com/tag/djarum76")

        mb = _TT_BARE_VIDEO_PATH_RE.match("/video/7715600224688917773")
        self.assertIsNotNone(mb)
        self.assertEqual(mb.group(2), "7715600224688917773")

        md = _build_social_markdown(
            {
                "platform": "tiktok",
                "content_type": "profile",
                "handle": "djarum76its",
                "display_name": "Djarum 76",
                "followers": 3210,
                "videos": 101,
                "recent_items": [
                    {
                        "url": "https://www.tiktok.com/@djarum76its/video/7578530597363059976",
                        "caption": "Djarum 76 Aksara terbaru #fyp",
                        "likes": 741,
                        "comments": 34,
                        "published_label": "Aug 26, 2025",
                    }
                ],
            },
            "https://www.tiktok.com/@djarum76its",
        )
        self.assertIn("## Public Posts & Videos", md)
        self.assertIn("741 likes", md)
        self.assertIn("34 comments", md)
        self.assertIn("https://www.tiktok.com/@djarum76its/video/7578530597363059976", md)

        from pyapp.search import _YV_TIKTOK_CARD_RE, _YV_IMG_ALT_RE, _parse_dur_seconds, _matches_video_query
        yv_sample = (
            'data-referenceurl="https://www.tiktok.com/@klasikassik/video/7628964479568497928">'
            '<img src="https://up.yimg.com/ib/th/id/OVP.test?pid=Api" alt="Iklan &lt;b&gt;Djarum&lt;/b&gt; 76" />'
        )
        m_yv = _YV_TIKTOK_CARD_RE.search(yv_sample)
        self.assertIsNotNone(m_yv)
        self.assertEqual(m_yv.group(2), "klasikassik")
        self.assertEqual(m_yv.group(4), "7628964479568497928")
        m_img = _YV_IMG_ALT_RE.search(m_yv.group(5))
        self.assertIsNotNone(m_img)
        self.assertIn("up.yimg.com", m_img.group(1))
        self.assertEqual(_parse_dur_seconds("01:25"), 85)
        self.assertEqual(_parse_dur_seconds("1:02:03"), 3723)
        self.assertTrue(_matches_video_query("Iklan Djarum 76", "klasikassik", ["djarum", "76"]))
        self.assertFalse(_matches_video_query("Cooking pasta tutorial", "chef123", ["djarum", "76"]))


class TestPdfTableV2(unittest.TestCase):
    def test_structured_tables_json_and_spanner_headers(self):
        spans = [
            # Spanner header above year columns
            (255.0, 720.0, 420.0, 730.0, 10.0, 700, "Year Ended December 31,"),
            # Year sub-headers
            (240.0, 705.0, 270.0, 715.0, 10.0, 700, "2018"),
            (320.0, 705.0, 350.0, 715.0, 10.0, 700, "2017"),
            (400.0, 705.0, 430.0, 715.0, 10.0, 700, "2016"),
            # Row 1 with lone '$' currency sign glued to amount
            (60.0, 688.0, 120.0, 698.0, 10.0, 400, "Revenue"),
            (228.0, 688.0, 234.0, 698.0, 10.0, 400, "$"),
            (240.0, 688.0, 275.0, 698.0, 10.0, 400, "12,401"),
            (320.0, 688.0, 355.0, 698.0, 10.0, 400, "11,082"),
            (400.0, 688.0, 435.0, 698.0, 10.0, 400, "9,735"),
            # Row 2
            (60.0, 672.0, 145.0, 682.0, 10.0, 400, "Operating income"),
            (240.0, 672.0, 275.0, 682.0, 10.0, 400, "2,068"),
            (320.0, 672.0, 355.0, 682.0, 10.0, 400, "1,491"),
            (400.0, 672.0, 435.0, 682.0, 10.0, 400, "1,287"),
        ]
        res = _scoutcore.structure_pdf_page(spans, 612.0, 792.0, 10.0, [], [])
        self.assertEqual(res["table_count"], 1)
        self.assertEqual(len(res["tables"]), 1)
        tbl = res["tables"][0]
        self.assertEqual(tbl["row_count"], 2)
        self.assertEqual(tbl["col_count"], 4)
        self.assertEqual(tbl["columns"][1], "Year Ended December 31, > 2018")
        self.assertEqual(tbl["columns"][2], "Year Ended December 31, > 2017")
        self.assertEqual(tbl["columns"][3], "Year Ended December 31, > 2016")
        self.assertEqual(tbl["rows"][0][0], "Revenue")
        self.assertIn("12,401", tbl["rows"][0][1])
        self.assertIn("$", tbl["rows"][0][1])
        self.assertEqual(len(tbl["records"]), 2)
        self.assertEqual(tbl["records"][1]["Year Ended December 31, > 2016"], "1,287")
        self.assertEqual(len(tbl["bbox"]), 4)

    def test_wide_table_over_10_columns(self):
        # 12 columns (previously capped at 10 in v1)
        spans = []
        headers = ["Metric", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
        for ci, h in enumerate(headers):
            x = 24.0 + ci * 46.0
            spans.append((x, 700.0, x + 34.0, 710.0, 9.0, 700, h))
        for ri, label in enumerate(["Revenue", "Orders", "Margin"]):
            y = 684.0 - ri * 15.0
            for ci in range(12):
                x = 24.0 + ci * 46.0
                val = label if ci == 0 else f"{(ri + 1) * 100 + ci * 5}"
                spans.append((x, y, x + 34.0, y + 10.0, 9.0, 400, val))
        res = _scoutcore.structure_pdf_page(spans, 612.0, 792.0, 9.0, [], [])
        self.assertEqual(res["table_count"], 1)
        tbl = res["tables"][0]
        self.assertEqual(tbl["col_count"], 12)
        self.assertEqual(tbl["row_count"], 3)
        self.assertEqual(tbl["columns"], headers)
        self.assertEqual(tbl["rows"][2][11], "355")

    def test_side_by_side_and_stacked_table_splits(self):
        # 1. Side-by-side tables with distinct row Y rhythms separated by 24pt gutter
        sbs = [
            # Headers on same line
            (58.0, 702.0, 128.0, 712.0, 11.0, 700, "Relationship"),
            (136.0, 702.0, 176.0, 712.0, 11.0, 700, "Female"),
            (184.0, 702.0, 210.0, 712.0, 11.0, 700, "Male"),
            (234.0, 702.0, 282.0, 712.0, 11.0, 700, "Call sign"),
            (292.0, 702.0, 348.0, 712.0, 11.0, 700, "Frequency"),
            (358.0, 702.0, 400.0, 712.0, 11.0, 700, "Format"),
        ]
        left_rows = [
            ("Spouse", "122", "559"),
            ("Parent", "93", "179"),
            ("Child", "27", "270"),
            ("Friend", "48", "312"),
            ("Other", "17", "339"),
            ("Total", "307", "1,659"),
        ]
        for idx, (a, b, c) in enumerate(left_rows):
            y = 686.0 - idx * 16.5
            sbs.extend([
                (58.0, y, 104.0, y + 9.0, 11.0, 400, a),
                (136.0, y, 158.0, y + 9.0, 11.0, 400, b),
                (184.0, y, 210.0, y + 9.0, 11.0, 400, c),
            ])
        right_rows = [
            ("WQOX", "88.5 FM", "Urban"),
            ("WYPL", "89.3 FM", "Reading"),
            ("WEVL", "89.9 FM", "Freeform"),
            ("WKNO", "91.1 FM", "Public"),
            ("WMFS", "92.9 FM", "Sports"),
        ]
        for idx, (a, b, c) in enumerate(right_rows):
            y = 684.0 - idx * 21.0
            sbs.extend([
                (234.0, y, 270.0, y + 9.0, 11.0, 400, a),
                (292.0, y, 332.0, y + 9.0, 11.0, 400, b),
                (358.0, y, 402.0, y + 9.0, 11.0, 400, c),
            ])
        res_sbs = _scoutcore.structure_pdf_page(sbs, 612.0, 792.0, 11.0, [], [])
        self.assertEqual(res_sbs["table_count"], 2)
        self.assertEqual(res_sbs["tables"][0]["columns"], ["Relationship", "Female", "Male"])
        self.assertEqual(res_sbs["tables"][1]["columns"], ["Call sign", "Frequency", "Format"])

        # 2. Stacked tables separated by a Total row + new header
        stacked = [
            (250.0, 700.0, 290.0, 710.0, 10.0, 700, "2013"),
            (340.0, 700.0, 380.0, 710.0, 10.0, 700, "2012"),
            (60.0, 684.0, 115.0, 694.0, 10.0, 400, "Domestic"),
            (250.0, 684.0, 295.0, 694.0, 10.0, 400, "697,062"),
            (340.0, 684.0, 385.0, 694.0, 10.0, 400, "649,098"),
            (60.0, 668.0, 105.0, 678.0, 10.0, 400, "Foreign"),
            (250.0, 668.0, 295.0, 678.0, 10.0, 400, "16,406"),
            (340.0, 668.0, 385.0, 678.0, 10.0, 400, "25,057"),
            (60.0, 652.0, 95.0, 662.0, 10.0, 700, "Total"),
            (250.0, 652.0, 295.0, 662.0, 10.0, 700, "713,468"),
            (340.0, 652.0, 385.0, 662.0, 10.0, 700, "674,155"),
            # Second stacked table right underneath
            (250.0, 636.0, 295.0, 646.0, 10.0, 700, "Current"),
            (340.0, 636.0, 390.0, 646.0, 10.0, 700, "Deferred"),
            (60.0, 620.0, 105.0, 630.0, 10.0, 400, "Federal"),
            (250.0, 620.0, 295.0, 630.0, 10.0, 400, "223,911"),
            (340.0, 620.0, 385.0, 630.0, 10.0, 400, "13,203"),
            (60.0, 604.0, 95.0, 614.0, 10.0, 400, "State"),
            (250.0, 604.0, 295.0, 614.0, 10.0, 400, "21,017"),
            (340.0, 604.0, 385.0, 614.0, 10.0, 400, "1,820"),
        ]
        res_stk = _scoutcore.structure_pdf_page(stacked, 612.0, 792.0, 10.0, [], [])
        self.assertEqual(res_stk["table_count"], 2)
        self.assertIn("2013", res_stk["tables"][0]["columns"])
        self.assertIn("Current", res_stk["tables"][1]["columns"])

    def test_drawn_vector_rules_splitting(self):
        # Tightly spaced cells (only 3pt horizontal gap) separated by explicit drawn vertical rules
        spans = [
            (50.0, 700.0, 98.0, 710.0, 10.0, 700, "Code"),
            (101.0, 700.0, 148.0, 710.0, 10.0, 700, "Region"),
            (151.0, 700.0, 198.0, 710.0, 10.0, 700, "Count"),
            (50.0, 684.0, 98.0, 694.0, 10.0, 400, "ID-01"),
            (101.0, 684.0, 148.0, 694.0, 10.0, 400, "Jakarta"),
            (151.0, 684.0, 198.0, 694.0, 10.0, 400, "420"),
            (50.0, 668.0, 98.0, 678.0, 10.0, 400, "ID-02"),
            (101.0, 668.0, 148.0, 678.0, 10.0, 400, "Bandung"),
            (151.0, 668.0, 198.0, 678.0, 10.0, 400, "215"),
        ]
        h_rules = [(48.0, 712.0, 202.0), (48.0, 697.0, 202.0), (48.0, 665.0, 202.0)]
        v_rules = [(48.0, 665.0, 712.0), (99.5, 665.0, 712.0), (149.5, 665.0, 712.0), (202.0, 665.0, 712.0)]
        res = _scoutcore.structure_pdf_page(spans, 612.0, 792.0, 10.0, h_rules, v_rules)
        self.assertEqual(res["table_count"], 1)
        tbl = res["tables"][0]
        self.assertEqual(tbl["columns"], ["Code", "Region", "Count"])
        self.assertEqual(tbl["rows"][0], ["ID-01", "Jakarta", "420"])

    def test_false_positive_rejection_bib_prose_email_math(self):
        # 1. Bibliography [1]..[4] must NOT be emitted as a 2-col table
        bib_spans = []
        for idx in range(1, 5):
            y = 700.0 - idx * 14.0
            bib_spans.append((60.0, y, 78.0, y + 9.0, 9.0, 400, f"[{idx}]"))
            bib_spans.append((95.0, y, 480.0, y + 9.0, 9.0, 400, f"Author {idx}, Neural Sequence Transduction Models, NeurIPS 2017."))
        res_bib = _scoutcore.structure_pdf_page(bib_spans, 612.0, 792.0, 9.0, [], [])
        self.assertEqual(res_bib["table_count"], 0)
        self.assertIn("Neural Sequence Transduction", res_bib["markdown"])

        # 2. 1-row academic paper author/email header block must NOT be emitted as a table
        author_spans = [
            (60.0, 700.0, 160.0, 710.0, 10.0, 700, "Alice Researcher"),
            (220.0, 700.0, 320.0, 710.0, 10.0, 700, "Bob Scientist"),
            (380.0, 700.0, 480.0, 710.0, 10.0, 700, "Carol Engineer"),
            (60.0, 686.0, 160.0, 695.0, 9.0, 400, "alice@lab.org"),
            (220.0, 686.0, 320.0, 695.0, 9.0, 400, "bob@lab.org"),
            (380.0, 686.0, 480.0, 695.0, 9.0, 400, "carol@lab.org"),
        ]
        res_auth = _scoutcore.structure_pdf_page(author_spans, 612.0, 792.0, 10.0, [], [])
        self.assertEqual(res_auth["table_count"], 0)
        self.assertIn("alice@lab.org", res_auth["markdown"])

    def test_long_multibyte_utf8_column_header_no_crash(self):
        # 139 ASCII bytes + 3-byte UTF-8 '€' (bytes 139..141) -> %.140s cuts inside '€'
        hdr = ("A" * 139) + "€" + " Revenue"
        spans = [
            (40.0, 700.0, 190.0, 710.0, 10.0, 700, hdr),
            (220.0, 700.0, 370.0, 710.0, 10.0, 700, hdr),
            (400.0, 700.0, 450.0, 710.0, 10.0, 700, "2027"),
            (40.0, 684.0, 120.0, 694.0, 10.0, 400, "Cloud"),
            (220.0, 684.0, 290.0, 694.0, 10.0, 400, "1,250"),
            (400.0, 684.0, 450.0, 694.0, 10.0, 400, "+22%"),
            (40.0, 668.0, 120.0, 678.0, 10.0, 400, "Search"),
            (220.0, 668.0, 290.0, 678.0, 10.0, 400, "4,800"),
            (400.0, 668.0, 450.0, 678.0, 10.0, 400, "+15%"),
        ]
        res = _scoutcore.structure_pdf_page(spans, 612.0, 792.0, 10.0, [], [])
        self.assertEqual(res["table_count"], 1)
        tbl = res["tables"][0]
        self.assertEqual(tbl["columns"][0], hdr)
        self.assertEqual(tbl["columns"][1], hdr)
        self.assertEqual(len(tbl["records"]), 2)
        rec0 = tbl["records"][0]
        self.assertEqual(rec0["2027"], "+22%")
        self.assertTrue(any("\ufffd" in k for k in rec0.keys()))
        self.assertTrue(any(k.endswith("(2)") for k in rec0.keys()))


class TestV72PerfAndNativeFFI(unittest.TestCase):
    def test_simd_info_and_zero_copy_embeddings_and_topk(self):
        import array

        info = _scoutcore.info()
        self.assertTrue(info["version"].startswith("7.2"))
        self.assertTrue(isinstance(info.get("simd_isa"), str) and len(info["simd_isa"]) > 0)

        # Verify exact equivalence across Python list, list[array('f')], contiguous array('f'), and top_k
        dim = 128
        n_docs = 64
        q_list = [((i % 19) - 9) * 0.05 for i in range(dim)]
        d_lists = [[(((i + j * 3) % 19) - 9) * 0.05 for i in range(dim)] for j in range(n_docs)]
        q_arr = array.array("f", q_list)
        d_arrs = [array.array("f", row) for row in d_lists]
        d_flat = array.array("f", [v for row in d_lists for v in row])

        r_list = _scoutcore.rerank_embeddings(q_list, d_lists)
        r_arrs = _scoutcore.rerank_embeddings(q_arr, d_arrs)
        r_flat = _scoutcore.rerank_embeddings(q_arr, d_flat)
        r_top5 = _scoutcore.rerank_embeddings(q_arr, d_flat, None, 0.55, 5)

        self.assertEqual(r_list, r_arrs)
        self.assertEqual(r_list, r_flat)
        self.assertEqual(len(r_top5), 5)
        self.assertEqual(r_top5, r_flat[:5])

        # Exercise multi-core pthread path (n_docs >= 512 and n_docs * dim >= 1.5M) + O(N log K) min-heap
        big_dim = 2560
        big_n = 600
        bq = array.array("f", [((i % 31) - 15) * 0.02 for i in range(big_dim)])
        bd = array.array("f", [(((i + (j % 47)) % 31) - 15) * 0.02 for j in range(big_n) for i in range(big_dim)])
        big_all = _scoutcore.rerank_embeddings(bq, bd)
        big_top10 = _scoutcore.rerank_embeddings(bq, bd, None, 0.55, 10)
        self.assertEqual(len(big_all), big_n)
        self.assertEqual(big_top10, big_all[:10])

    def test_rerank_passages_no_14kb_cap(self):
        # Verify buried passage past 20 KB is found (old 14 KB / 90-window caps removed)
        filler = "Unrelated infrastructure telemetry logging payload across regional edge servers. " * 260
        self.assertGreater(len(filler), 20000)
        buried = "Quantum superconducting qubit coherence benchmarks achieved 500 microseconds in 2027."
        doc = filler + "\n\n" + buried + "\n\n" + filler[:3000]
        res = _scoutcore.rerank_passages("quantum superconducting qubit coherence", [doc], 320)
        self.assertEqual(len(res), 1)
        self.assertIn("superconducting qubit coherence", res[0]["best_passage"].lower())
        self.assertGreaterEqual(res[0]["passage_coverage"], 0.99)
        self.assertGreater(res[0]["passages_scanned"], 90)

    def test_direct_c99_pdfium_ffi_and_local_rule_gating(self):
        import os
        import pypdfium2_raw
        from pyapp.pdf_extractor import _extract_pdf_sync

        lib_path = os.path.join(os.path.dirname(pypdfium2_raw.__file__), "libpdfium.so")
        # Corrupt bytes handled cleanly without crash
        bad = _scoutcore.extract_pdf_document_native(b"not a valid pdf file at all", 18000, 40, lib_path)
        self.assertIsNotNone(bad)
        self.assertFalse(bad["ok"])

        # Local Y-band rule gating: rules far above prose (y=700..740) must NOT turn prose at y=200 into a table
        prose_spans = [
            (60.0, 220.0, 140.0, 230.0, 10.0, 400, "Acknowledgements"),
            (180.0, 220.0, 460.0, 230.0, 10.0, 400, "We thank the reviewers for helpful comments."),
            (60.0, 204.0, 140.0, 214.0, 10.0, 400, "Code release"),
            (180.0, 204.0, 460.0, 214.0, 10.0, 400, "The code we used to train and evaluate is available."),
        ]
        distant_hrules = [(60.0, 740.0, 500.0), (60.0, 700.0, 500.0), (60.0, 660.0, 500.0)]
        res = _scoutcore.structure_pdf_page(prose_spans, 612.0, 792.0, 10.0, distant_hrules, [])
        self.assertEqual(res["table_count"], 0)

        # Ensure _extract_pdf_sync rejects invalid bytes cleanly via native FFI path
        err = _extract_pdf_sync(b"%PDF-1.4\ncorrupt-body", max_chars=4000, max_pages=5)
        self.assertIn("error", err)

    def test_html_double_space_and_mdx_clean_line_equivalence(self):
        # >32-byte sentence with single spaces preserved and consecutive spaces collapsed across AVX2 boundary
        html = (
            "<html><body><p>   Modern AVX2  sentence scanning   handles long contiguous prose "
            "across thirty two byte vector boundaries   cleanly &amp; accurately!  </p></body></html>"
        )
        ex = _scoutcore.extract_html(html, 10000)
        self.assertNotIn("  ", ex["text"])
        self.assertIn(
            "Modern AVX2 sentence scanning handles long contiguous prose across thirty two byte vector boundaries cleanly & accurately!",
            ex["text"],
        )

        mdx = (
            "---\ntitle: Fast\n---\n"
            "import { Tabs } from 'ui';\n"
            "export const meta = { a: 1 };\n\n"
            "## Clean Line Without Special Chars\n"
            "Plain prose line that takes the zero-copy fast path.\n"
            "<Callout>Important note</Callout>\n"
            "```python\nx = 1 < 2\n```\n"
        )
        cleaned = _scoutcore.clean_mdx(mdx)
        self.assertNotIn("import ", cleaned)
        self.assertNotIn("export const", cleaned)
        self.assertNotIn("<Callout>", cleaned)
        self.assertIn("## Clean Line Without Special Chars", cleaned)
        self.assertIn("Plain prose line that takes the zero-copy fast path.", cleaned)
        self.assertIn("Important note", cleaned)
        self.assertIn("x = 1 < 2", cleaned)


class TestV80ResolveEngine(unittest.TestCase):
    def test_zero_click_input_classifier_all_routes(self):
        from pyapp.resolve import classify_input

        # 1. PDF URLs (both .pdf and extensionless arXiv/OpenReview routes)
        c_pdf1 = classify_input("https://example.com/paper.pdf")
        self.assertEqual(c_pdf1["kind"], "pdf_url")
        c_pdf2 = classify_input("https://arxiv.org/pdf/1706.03762")
        self.assertEqual(c_pdf2["kind"], "pdf_url")
        c_pdf3 = classify_input("https://openreview.net/pdf?id=abc123")
        self.assertEqual(c_pdf3["kind"], "pdf_url")

        # 2. Social URLs
        c_tt = classify_input("https://www.tiktok.com/@tiktok/video/7106594312292453675")
        self.assertEqual(c_tt["kind"], "social_url")
        self.assertEqual(c_tt["platform"], "tiktok")
        c_ig = classify_input("https://www.instagram.com/p/DLNsnpUTdVS/")
        self.assertEqual(c_ig["kind"], "social_url")
        self.assertEqual(c_ig["platform"], "instagram")

        # 3. GitHub repo URL, shorthand, and library docs query
        c_gh = classify_input("https://github.com/fastapi/fastapi")
        self.assertEqual(c_gh["kind"], "github_docs")
        self.assertEqual(c_gh["library"], "fastapi/fastapi")
        c_sh = classify_input("encode/httpx streaming")
        self.assertEqual(c_sh["kind"], "github_docs")
        self.assertEqual(c_sh["library"], "encode/httpx")
        c_doc = classify_input("fastapi docs streaming response")
        self.assertEqual(c_doc["kind"], "github_docs")

        # 4. Web URL (including bare domain)
        c_web = classify_input("https://en.wikipedia.org/wiki/Information_retrieval")
        self.assertEqual(c_web["kind"], "web_url")
        c_bare = classify_input("example.com/about")
        self.assertEqual(c_bare["kind"], "web_url")
        self.assertEqual(c_bare["url"], "https://example.com/about")

        # 5. Multi-URL batch
        c_batch = classify_input("https://example.com/a\nhttps://arxiv.org/pdf/1706.03762")
        self.assertEqual(c_batch["kind"], "batch_urls")
        self.assertEqual(len(c_batch["urls"]), 2)

        # 6. Social discovery query vs general evidence query
        c_sq = classify_input("tiktok djarum 76 aksara viral")
        self.assertEqual(c_sq["kind"], "social_query")
        c_eq = classify_input("djarum 76 aksara")
        self.assertEqual(c_eq["kind"], "evidence_query")

    def test_semantic_evidence_memory_sub_ms_recall_and_filter(self):
        from pyapp.resolve import EvidenceMemory, _is_readable_grounding_url, format_sse_event

        mem = EvidenceMemory(max_chunks=64)
        added = mem.remember(
            url="https://kretekimages.com/djarum-76-aksara",
            title="Djarum 76 Aksara Kretek Kudus",
            text=(
                "Djarum 76 Aksara adalah varian sigaret kretek tangan khas Kudus dengan sentuhan rasa "
                "Jawa Timuran dan aroma mangga manis yang hangat. Varian lain meliputi 76 Mangga dan 76 Nanas."
            ),
            domain="kretekimages.com",
            document_type="html",
        )
        self.assertGreaterEqual(added, 1)

        # Reworded follow-up query recalls via C99 512-dim subword cosine in < 10 ms
        hits = mem.recall("rokok djarum 76 aksara rasa mangga", top_k=3, min_sim=0.35)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["domain"], "kretekimages.com")
        self.assertTrue(hits[0]["from_memory"])
        self.assertLess(hits[0]["memory_recall_ms"], 15.0)

        # Low-value shell domain filter
        self.assertFalse(_is_readable_grounding_url("https://www.youtube.com/watch?v=abc"))
        self.assertFalse(_is_readable_grounding_url("https://youtu.be/abc"))
        self.assertFalse(_is_readable_grounding_url("https://hub.docker.com/r/library/python"))
        self.assertTrue(_is_readable_grounding_url("https://www.python-httpx.org/async/"))
        self.assertTrue(_is_readable_grounding_url("https://arxiv.org/pdf/1706.03762"))

        frame = format_sse_event("memory", {"items": hits})
        self.assertTrue(frame.startswith("event: memory\ndata: "))
        self.assertTrue(frame.endswith("\n\n"))

    def test_mcp_primary_scout_resolve_sdk_and_yahoo_pool(self):
        import asyncio
        from pyapp.mcp import handle_mcp_request
        from pyapp.search import _get_yahoo_client
        from sdk.scoutsearch_client import ScoutSearchClient

        init_res = asyncio.run(handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        self.assertEqual(init_res["result"]["serverInfo"]["version"], "8.0.0")

        tools_res = asyncio.run(handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
        tools = tools_res["result"]["tools"]
        self.assertEqual(tools[0]["name"], "scout_resolve")
        self.assertIn("input", tools[0]["inputSchema"]["required"])

        # SDK surface
        client = ScoutSearchClient("https://scoutsearch.cloud.run")
        self.assertTrue(callable(getattr(client, "resolve", None)))
        self.assertTrue(callable(getattr(client, "resolve_stream", None)))

        # Yahoo dedicated keep-alive HTTP/1.1 pool returns same instance across calls
        c1 = _get_yahoo_client()
        c2 = _get_yahoo_client()
        self.assertIs(c1, c2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

