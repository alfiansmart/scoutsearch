#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>

#include <ctype.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* ============================================================================
 * ScoutSearch Native C Core (_scoutcore)
 * Compiled with GCC -O3 targeting CPython Stable ABI (abi3, Python 3.11+).
 * Releases the GIL during HTML parsing, BM25F ranking, MMR diversity,
 * chunking, and extractive synthesis.
 * ============================================================================ */

/* ---------- Dynamic Byte Buffer ---------- */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static int sb_init(StrBuf *sb, size_t initial_cap) {
    sb->cap = initial_cap < 64 ? 64 : initial_cap;
    sb->len = 0;
    sb->data = (char *)malloc(sb->cap);
    if (!sb->data) return 0;
    sb->data[0] = '\0';
    return 1;
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static int sb_grow(StrBuf *sb, size_t need) {
    size_t ncap = sb->cap ? sb->cap * 2 : 64;
    while (ncap < need) ncap *= 2;
    char *ndata = (char *)realloc(sb->data, ncap);
    if (!ndata) return 0;
    sb->data = ndata;
    sb->cap = ncap;
    return 1;
}

static inline int sb_reserve(StrBuf *sb, size_t extra) {
    size_t need = sb->len + extra + 1;
    if (need <= sb->cap) return 1;
    return sb_grow(sb, need);
}

static inline int sb_putc(StrBuf *sb, char c) {
    if (sb->len + 2 > sb->cap && !sb_grow(sb, sb->len + 2)) return 0;
    sb->data[sb->len++] = c;
    sb->data[sb->len] = '\0';
    return 1;
}

static inline int sb_puts(StrBuf *sb, const char *s, size_t n) {
    if (n == 0) return 1;
    if (sb->len + n + 1 > sb->cap && !sb_grow(sb, sb->len + n + 1)) return 0;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 1;
}

static inline int sb_put_cstr(StrBuf *sb, const char *s) {
    return sb_puts(sb, s, strlen(s));
}

/* ---------- Pre-interned PyUnicode Dict Keys (Eliminates Temporary String Allocs) ---------- */
typedef struct {
    PyObject *title;
    PyObject *url;
    PyObject *domain;
    PyObject *snippet;
    PyObject *content;
    PyObject *rrf_score;
    PyObject *source_count;
    PyObject *authority;
    PyObject *recency;
    PyObject *index;
    PyObject *score;
    PyObject *bm25;
    PyObject *phrase;
    PyObject *fuzzy;
    PyObject *phonetic;
    PyObject *cross_lingual;
    PyObject *coverage;
    PyObject *cosine;
    PyObject *hybrid_score;
    PyObject *semantic_score;
    PyObject *best_passage;
    PyObject *passage_score;
    PyObject *passage_coverage;
    PyObject *passages_scanned;
    PyObject *hamming;
    PyObject *similarity;
    PyObject *same_domain;
    int ready;
} ScoutKeys;

static ScoutKeys g_keys = {0};

static void scoutcore_init_keys(void) {
    if (g_keys.ready) return;
    g_keys.title = PyUnicode_InternFromString("title");
    g_keys.url = PyUnicode_InternFromString("url");
    g_keys.domain = PyUnicode_InternFromString("domain");
    g_keys.snippet = PyUnicode_InternFromString("snippet");
    g_keys.content = PyUnicode_InternFromString("content");
    g_keys.rrf_score = PyUnicode_InternFromString("rrf_score");
    g_keys.source_count = PyUnicode_InternFromString("source_count");
    g_keys.authority = PyUnicode_InternFromString("authority");
    g_keys.recency = PyUnicode_InternFromString("recency");
    g_keys.index = PyUnicode_InternFromString("index");
    g_keys.score = PyUnicode_InternFromString("score");
    g_keys.bm25 = PyUnicode_InternFromString("bm25");
    g_keys.phrase = PyUnicode_InternFromString("phrase");
    g_keys.fuzzy = PyUnicode_InternFromString("fuzzy");
    g_keys.phonetic = PyUnicode_InternFromString("phonetic");
    g_keys.cross_lingual = PyUnicode_InternFromString("cross_lingual");
    g_keys.coverage = PyUnicode_InternFromString("coverage");
    g_keys.cosine = PyUnicode_InternFromString("cosine");
    g_keys.hybrid_score = PyUnicode_InternFromString("hybrid_score");
    g_keys.semantic_score = PyUnicode_InternFromString("semantic_score");
    g_keys.best_passage = PyUnicode_InternFromString("best_passage");
    g_keys.passage_score = PyUnicode_InternFromString("passage_score");
    g_keys.passage_coverage = PyUnicode_InternFromString("passage_coverage");
    g_keys.passages_scanned = PyUnicode_InternFromString("passages_scanned");
    g_keys.hamming = PyUnicode_InternFromString("hamming");
    g_keys.similarity = PyUnicode_InternFromString("similarity");
    g_keys.same_domain = PyUnicode_InternFromString("same_domain");
    g_keys.ready = 1;
}

/* ---------- Branchless L1-Resident ASCII LUTs & O(1) Stopword Set ---------- */
static uint8_t g_tok_lut[256];
static uint8_t g_lower_lut[256];
static uint8_t g_alnum_lut[256];
static uint8_t g_html_stop_lut[256];
static uint8_t g_html_text_stop_lut[256];
static uint64_t g_stopword_set[256];
static int g_tables_ready = 0;

/* Runtime-dispatched SIMD kernels (AVX-512F -> AVX2+FMA -> Scalar) */
typedef void (*DotNormFn)(const float *a, const float *b, size_t n, float *out_dot, float *out_nb);
typedef void (*DotNorm4Fn)(const float *q, const float *b0, const float *b1, const float *b2, const float *b3,
                           size_t n, float out_dot[4], float out_nb[4]);
typedef size_t (*HtmlTextScanFn)(const char *p, size_t n, int prev_sp);

static void dot_norm_scalar(const float *a, const float *b, size_t n, float *out_dot, float *out_nb) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        float b0 = b[i], b1 = b[i + 1], b2 = b[i + 2], b3 = b[i + 3];
        d0 += a[i] * b0; n0 += b0 * b0;
        d1 += a[i + 1] * b1; n1 += b1 * b1;
        d2 += a[i + 2] * b2; n2 += b2 * b2;
        d3 += a[i + 3] * b3; n3 += b3 * b3;
    }
    float dot = (d0 + d1) + (d2 + d3);
    float nb = (n0 + n1) + (n2 + n3);
    for (; i < n; i++) {
        dot += a[i] * b[i];
        nb += b[i] * b[i];
    }
    *out_dot = dot;
    *out_nb = nb;
}

static void dot_norm4_scalar(const float *q, const float *b0, const float *b1, const float *b2, const float *b3,
                             size_t n, float out_dot[4], float out_nb[4]) {
    dot_norm_scalar(q, b0, n, &out_dot[0], &out_nb[0]);
    dot_norm_scalar(q, b1, n, &out_dot[1], &out_nb[1]);
    dot_norm_scalar(q, b2, n, &out_dot[2], &out_nb[2]);
    dot_norm_scalar(q, b3, n, &out_dot[3], &out_nb[3]);
}

static size_t html_text_scan_scalar(const char *p, size_t n, int prev_sp) {
    size_t i = 0;
    uint8_t ps = (uint8_t)(prev_sp ? 1 : 0);
    while (i < n) {
        unsigned char c = (unsigned char)p[i];
        if (g_html_text_stop_lut[c]) break;
        if (c == ' ') {
            if (ps) break;
            ps = 1;
        } else {
            ps = 0;
        }
        i++;
    }
    return i;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void dot_norm_avx2(const float *a, const float *b, size_t n, float *out_dot, float *out_nb) {
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
    __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
    __m256 n2 = _mm256_setzero_ps(), n3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 31 < n; i += 32) {
        __m256 a0 = _mm256_loadu_ps(a + i),      b0 = _mm256_loadu_ps(b + i);
        __m256 a1 = _mm256_loadu_ps(a + i + 8),  b1 = _mm256_loadu_ps(b + i + 8);
        __m256 a2 = _mm256_loadu_ps(a + i + 16), b2 = _mm256_loadu_ps(b + i + 16);
        __m256 a3 = _mm256_loadu_ps(a + i + 24), b3 = _mm256_loadu_ps(b + i + 24);
        d0 = _mm256_fmadd_ps(a0, b0, d0); n0 = _mm256_fmadd_ps(b0, b0, n0);
        d1 = _mm256_fmadd_ps(a1, b1, d1); n1 = _mm256_fmadd_ps(b1, b1, n1);
        d2 = _mm256_fmadd_ps(a2, b2, d2); n2 = _mm256_fmadd_ps(b2, b2, n2);
        d3 = _mm256_fmadd_ps(a3, b3, d3); n3 = _mm256_fmadd_ps(b3, b3, n3);
    }
    for (; i + 7 < n; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i), bv = _mm256_loadu_ps(b + i);
        d0 = _mm256_fmadd_ps(av, bv, d0);
        n0 = _mm256_fmadd_ps(bv, bv, n0);
    }
    __m256 dsum = _mm256_add_ps(_mm256_add_ps(d0, d1), _mm256_add_ps(d2, d3));
    __m256 nsum = _mm256_add_ps(_mm256_add_ps(n0, n1), _mm256_add_ps(n2, n3));
    float dtmp[8], ntmp[8];
    _mm256_storeu_ps(dtmp, dsum);
    _mm256_storeu_ps(ntmp, nsum);
    float dot = (dtmp[0] + dtmp[1] + dtmp[2] + dtmp[3]) + (dtmp[4] + dtmp[5] + dtmp[6] + dtmp[7]);
    float nb  = (ntmp[0] + ntmp[1] + ntmp[2] + ntmp[3]) + (ntmp[4] + ntmp[5] + ntmp[6] + ntmp[7]);
    for (; i < n; i++) {
        dot += a[i] * b[i];
        nb += b[i] * b[i];
    }
    *out_dot = dot;
    *out_nb = nb;
}

__attribute__((target("avx2,fma")))
static void dot_norm4_avx2(const float *q, const float *b0, const float *b1, const float *b2, const float *b3,
                           size_t n, float out_dot[4], float out_nb[4]) {
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
    __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
    __m256 n2 = _mm256_setzero_ps(), n3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 qv = _mm256_loadu_ps(q + i);
        __m256 v0 = _mm256_loadu_ps(b0 + i);
        __m256 v1 = _mm256_loadu_ps(b1 + i);
        __m256 v2 = _mm256_loadu_ps(b2 + i);
        __m256 v3 = _mm256_loadu_ps(b3 + i);
        d0 = _mm256_fmadd_ps(qv, v0, d0); n0 = _mm256_fmadd_ps(v0, v0, n0);
        d1 = _mm256_fmadd_ps(qv, v1, d1); n1 = _mm256_fmadd_ps(v1, v1, n1);
        d2 = _mm256_fmadd_ps(qv, v2, d2); n2 = _mm256_fmadd_ps(v2, v2, n2);
        d3 = _mm256_fmadd_ps(qv, v3, d3); n3 = _mm256_fmadd_ps(v3, v3, n3);
    }
    __m256 ds[4] = {d0, d1, d2, d3};
    __m256 ns[4] = {n0, n1, n2, n3};
    const float *bs[4] = {b0, b1, b2, b3};
    for (int r = 0; r < 4; r++) {
        float dt[8], nt[8];
        _mm256_storeu_ps(dt, ds[r]);
        _mm256_storeu_ps(nt, ns[r]);
        float dot = (dt[0] + dt[1] + dt[2] + dt[3]) + (dt[4] + dt[5] + dt[6] + dt[7]);
        float nb  = (nt[0] + nt[1] + nt[2] + nt[3]) + (nt[4] + nt[5] + nt[6] + nt[7]);
        for (size_t k = i; k < n; k++) { dot += q[k] * bs[r][k]; nb += bs[r][k] * bs[r][k]; }
        out_dot[r] = dot;
        out_nb[r] = nb;
    }
}

__attribute__((target("avx512f")))
static void dot_norm_avx512(const float *a, const float *b, size_t n, float *out_dot, float *out_nb) {
    __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
    __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
    __m512 n0 = _mm512_setzero_ps(), n1 = _mm512_setzero_ps();
    __m512 n2 = _mm512_setzero_ps(), n3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 63 < n; i += 64) {
        __m512 a0 = _mm512_loadu_ps(a + i),      b0 = _mm512_loadu_ps(b + i);
        __m512 a1 = _mm512_loadu_ps(a + i + 16), b1 = _mm512_loadu_ps(b + i + 16);
        __m512 a2 = _mm512_loadu_ps(a + i + 32), b2 = _mm512_loadu_ps(b + i + 32);
        __m512 a3 = _mm512_loadu_ps(a + i + 48), b3 = _mm512_loadu_ps(b + i + 48);
        d0 = _mm512_fmadd_ps(a0, b0, d0); n0 = _mm512_fmadd_ps(b0, b0, n0);
        d1 = _mm512_fmadd_ps(a1, b1, d1); n1 = _mm512_fmadd_ps(b1, b1, n1);
        d2 = _mm512_fmadd_ps(a2, b2, d2); n2 = _mm512_fmadd_ps(b2, b2, n2);
        d3 = _mm512_fmadd_ps(a3, b3, d3); n3 = _mm512_fmadd_ps(b3, b3, n3);
    }
    for (; i + 15 < n; i += 16) {
        __m512 av = _mm512_loadu_ps(a + i), bv = _mm512_loadu_ps(b + i);
        d0 = _mm512_fmadd_ps(av, bv, d0);
        n0 = _mm512_fmadd_ps(bv, bv, n0);
    }
    __m512 dsum = _mm512_add_ps(_mm512_add_ps(d0, d1), _mm512_add_ps(d2, d3));
    __m512 nsum = _mm512_add_ps(_mm512_add_ps(n0, n1), _mm512_add_ps(n2, n3));
    float dot = _mm512_reduce_add_ps(dsum);
    float nb  = _mm512_reduce_add_ps(nsum);
    for (; i < n; i++) {
        dot += a[i] * b[i];
        nb += b[i] * b[i];
    }
    *out_dot = dot;
    *out_nb = nb;
}

__attribute__((target("avx512f")))
static void dot_norm4_avx512(const float *q, const float *b0, const float *b1, const float *b2, const float *b3,
                             size_t n, float out_dot[4], float out_nb[4]) {
    /* Load q once per 4 doc rows (cuts query L1 load pressure 4x, saturates FMA ports) */
    __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
    __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
    __m512 n0 = _mm512_setzero_ps(), n1 = _mm512_setzero_ps();
    __m512 n2 = _mm512_setzero_ps(), n3 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 v0 = _mm512_loadu_ps(b0 + i);
        __m512 v1 = _mm512_loadu_ps(b1 + i);
        __m512 v2 = _mm512_loadu_ps(b2 + i);
        __m512 v3 = _mm512_loadu_ps(b3 + i);
        d0 = _mm512_fmadd_ps(qv, v0, d0); n0 = _mm512_fmadd_ps(v0, v0, n0);
        d1 = _mm512_fmadd_ps(qv, v1, d1); n1 = _mm512_fmadd_ps(v1, v1, n1);
        d2 = _mm512_fmadd_ps(qv, v2, d2); n2 = _mm512_fmadd_ps(v2, v2, n2);
        d3 = _mm512_fmadd_ps(qv, v3, d3); n3 = _mm512_fmadd_ps(v3, v3, n3);
    }
    float rd0 = _mm512_reduce_add_ps(d0), rn0 = _mm512_reduce_add_ps(n0);
    float rd1 = _mm512_reduce_add_ps(d1), rn1 = _mm512_reduce_add_ps(n1);
    float rd2 = _mm512_reduce_add_ps(d2), rn2 = _mm512_reduce_add_ps(n2);
    float rd3 = _mm512_reduce_add_ps(d3), rn3 = _mm512_reduce_add_ps(n3);
    for (; i < n; i++) {
        float qx = q[i];
        float x0 = b0[i], x1 = b1[i], x2 = b2[i], x3 = b3[i];
        rd0 += qx * x0; rn0 += x0 * x0;
        rd1 += qx * x1; rn1 += x1 * x1;
        rd2 += qx * x2; rn2 += x2 * x2;
        rd3 += qx * x3; rn3 += x3 * x3;
    }
    out_dot[0] = rd0; out_nb[0] = rn0;
    out_dot[1] = rd1; out_nb[1] = rn1;
    out_dot[2] = rd2; out_nb[2] = rn2;
    out_dot[3] = rd3; out_nb[3] = rn3;
}

__attribute__((target("avx2")))
static size_t html_text_scan_avx2(const char *p, size_t n, int prev_sp) {
    /* Scans entire sentences at 32 bytes/iter: only stops on <, &, \n, \r, \t, or consecutive spaces */
    const __m256i v_lt = _mm256_set1_epi8('<');
    const __m256i v_amp = _mm256_set1_epi8('&');
    const __m256i v_sp = _mm256_set1_epi8(' ');
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_cr = _mm256_set1_epi8('\r');
    const __m256i v_tab = _mm256_set1_epi8('\t');
    uint32_t carry_sp = prev_sp ? 1u : 0u;
    size_t i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
        __m256i m1 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_lt), _mm256_cmpeq_epi8(v, v_amp));
        __m256i m2 = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_nl), _mm256_cmpeq_epi8(v, v_cr));
        __m256i m3 = _mm256_or_si256(_mm256_or_si256(m1, m2), _mm256_cmpeq_epi8(v, v_tab));
        uint32_t stop_bits = (uint32_t)_mm256_movemask_epi8(m3);
        uint32_t sp_bits = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_sp));
        uint32_t dbl_sp = sp_bits & ((sp_bits << 1) | carry_sp);
        uint32_t mask = stop_bits | dbl_sp;
        if (mask) return i + (size_t)__builtin_ctz(mask);
        carry_sp = (sp_bits >> 31) & 1u;
    }
    uint8_t ps = (uint8_t)carry_sp;
    while (i < n) {
        unsigned char c = (unsigned char)p[i];
        if (g_html_text_stop_lut[c]) break;
        if (c == ' ') {
            if (ps) break;
            ps = 1;
        } else {
            ps = 0;
        }
        i++;
    }
    return i;
}
#endif

static DotNormFn g_dot_norm_fn = dot_norm_scalar;
static DotNorm4Fn g_dot_norm4_fn = dot_norm4_scalar;
static HtmlTextScanFn g_html_text_scan = html_text_scan_scalar;
static const char *g_simd_isa = "scalar";

/* ---------- Fast FNV-1a 64-bit Hash ---------- */
static inline uint64_t fnv1a_64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = g_lower_lut[(unsigned char)a[i]];
        unsigned char cb = g_lower_lut[(unsigned char)b[i]];
        if (ca != cb) return (int)ca - (int)cb;
        if (ca == '\0') return 0;
    }
    return 0;
}

/* ---------- Stopwords (O(1) Hash Set) & Lightweight Suffix Stemmer ---------- */
static const char *STOPWORDS[] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "may", "me", "more", "most", "my", "no", "not", "now", "of", "on",
    "or", "other", "our", "out", "over", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "up", "us", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "why",
    "will", "with", "would", "you", "your", "about", "best", "guide", "using",
    "vs", "versus", NULL
};

static void scoutcore_init_tables(void) {
    if (g_tables_ready) return;
    for (int i = 0; i < 256; i++) {
        g_lower_lut[i] = (uint8_t)((i >= 'A' && i <= 'Z') ? (i + 32) : i);
        g_alnum_lut[i] = (uint8_t)((i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z') || (i >= '0' && i <= '9'));
        g_tok_lut[i] = (uint8_t)(g_alnum_lut[i] || i == '+' || i == '#' || i == '_');
        g_html_stop_lut[i] = (uint8_t)(i == '<' || i == '&' || i == ' ' || i == '\n' || i == '\r' || i == '\t');
        g_html_text_stop_lut[i] = (uint8_t)(i == '<' || i == '&' || i == '\n' || i == '\r' || i == '\t');
    }
    memset(g_stopword_set, 0, sizeof(g_stopword_set));
    for (int i = 0; STOPWORDS[i] != NULL; i++) {
        size_t sl = strlen(STOPWORDS[i]);
        uint64_t h = fnv1a_64(STOPWORDS[i], sl);
        if (h == 0ULL) h = 1ULL;
        uint32_t slot = (uint32_t)((h ^ (h >> 16)) & 255u);
        while (g_stopword_set[slot] != 0ULL) slot = (slot + 1u) & 255u;
        g_stopword_set[slot] = h;
    }
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) {
        g_dot_norm_fn = dot_norm_avx512;
        g_dot_norm4_fn = dot_norm4_avx512;
        g_html_text_scan = html_text_scan_avx2;
        g_simd_isa = "AVX-512F + AVX2";
    } else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        g_dot_norm_fn = dot_norm_avx2;
        g_dot_norm4_fn = dot_norm4_avx2;
        g_html_text_scan = html_text_scan_avx2;
        g_simd_isa = "AVX2 + FMA";
    } else if (__builtin_cpu_supports("avx2")) {
        g_html_text_scan = html_text_scan_avx2;
        g_simd_isa = "AVX2";
    }
#endif
    g_tables_ready = 1;
}

static inline int is_stopword(const char *s, size_t len) {
    if (len < 2) return 1;
    if (len > 7) return 0;
    uint64_t h = fnv1a_64(s, len);
    if (h == 0ULL) h = 1ULL;
    uint32_t slot = (uint32_t)((h ^ (h >> 16)) & 255u);
    while (g_stopword_set[slot] != 0ULL) {
        if (g_stopword_set[slot] == h) return 1;
        slot = (slot + 1u) & 255u;
    }
    return 0;
}

static size_t stem_token(char *buf, size_t len) {
    if (len <= 4) return len;
    /* Preserve technical names containing dots/plus/sharp/digits */
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (c == '.' || c == '+' || c == '#' || (c >= '0' && c <= '9')) {
            return len;
        }
    }
    if (len > 5 && memcmp(buf + len - 3, "ies", 3) == 0) {
        buf[len - 3] = 'y';
        buf[len - 2] = '\0';
        return len - 2;
    }
    if (len > 6 && memcmp(buf + len - 3, "ing", 3) == 0) {
        size_t nlen = len - 3;
        if (nlen >= 3 && buf[nlen - 1] == buf[nlen - 2] &&
            buf[nlen - 1] != 'l' && buf[nlen - 1] != 's') {
            nlen--;
        }
        buf[nlen] = '\0';
        return nlen;
    }
    if (len > 6 && memcmp(buf + len - 4, "ment", 4) == 0) {
        buf[len - 4] = '\0';
        return len - 4;
    }
    if (len > 6 && memcmp(buf + len - 4, "ness", 4) == 0) {
        buf[len - 4] = '\0';
        return len - 4;
    }
    if (len > 5 && memcmp(buf + len - 2, "ed", 2) == 0) {
        buf[len - 2] = '\0';
        return len - 2;
    }
    if (len > 5 && memcmp(buf + len - 2, "es", 2) == 0 &&
        (buf[len - 3] == 's' || buf[len - 3] == 'x' || buf[len - 3] == 'h' || buf[len - 3] == 'z')) {
        buf[len - 2] = '\0';
        return len - 2;
    }
    if (len > 4 && buf[len - 1] == 's' && buf[len - 2] != 's' && buf[len - 2] != 'u' && buf[len - 2] != 'i') {
        buf[len - 1] = '\0';
        return len - 1;
    }
    return len;
}

typedef struct {
    uint64_t hash;
    char text[40];
    uint8_t len;
} Token;

typedef struct {
    Token *items;
    size_t count;
    size_t cap;
} TokenVec;

static void tv_init(TokenVec *tv) {
    tv->items = NULL;
    tv->count = 0;
    tv->cap = 0;
}

static void tv_free(TokenVec *tv) {
    free(tv->items);
    tv->items = NULL;
    tv->count = 0;
    tv->cap = 0;
}

static int tv_push(TokenVec *tv, const char *tok, size_t len) {
    if (tv->count >= tv->cap) {
        size_t ncap = tv->cap == 0 ? 32 : tv->cap * 2;
        Token *ni = (Token *)realloc(tv->items, ncap * sizeof(Token));
        if (!ni) return 0;
        tv->items = ni;
        tv->cap = ncap;
    }
    if (len > 39) len = 39;
    Token *t = &tv->items[tv->count++];
    memcpy(t->text, tok, len);
    t->text[len] = '\0';
    t->len = (uint8_t)len;
    t->hash = fnv1a_64(t->text, len);
    return 1;
}

static inline int is_tok_char(unsigned char c) {
    return (int)g_tok_lut[c];
}

static void tokenize_into(const char *text, size_t text_len, TokenVec *out, size_t max_tokens, int keep_stopwords) {
    char buf[48];
    size_t i = 0;
    while (i < text_len && out->count < max_tokens) {
        while (i < text_len && !g_tok_lut[(unsigned char)text[i]]) i++;
        if (i >= text_len) break;
        size_t blen = 0;
        while (i < text_len) {
            unsigned char c = (unsigned char)text[i];
            if (g_tok_lut[c]) {
                if (blen < 39) buf[blen++] = (char)g_lower_lut[c];
                i++;
            } else if ((c == '.' || c == '-') && i + 1 < text_len && g_tok_lut[(unsigned char)text[i + 1]]) {
                if (blen < 39) buf[blen++] = (char)c;
                i++;
            } else {
                break;
            }
        }
        buf[blen] = '\0';
        if (blen >= 2 && (keep_stopwords || !is_stopword(buf, blen))) {
            blen = stem_token(buf, blen);
            if (blen >= 2) {
                tv_push(out, buf, blen);
            }
        }
    }
}

static size_t tokenize_hashes_buf(const char *text, size_t text_len, uint64_t *out_hashes, size_t max_tokens, int keep_stopwords) {
    char buf[48];
    size_t i = 0, added = 0;
    while (i < text_len && added < max_tokens) {
        while (i < text_len && !g_tok_lut[(unsigned char)text[i]]) i++;
        if (i >= text_len) break;
        size_t blen = 0;
        while (i < text_len) {
            unsigned char c = (unsigned char)text[i];
            if (g_tok_lut[c]) {
                if (blen < 39) buf[blen++] = (char)g_lower_lut[c];
                i++;
            } else if ((c == '.' || c == '-') && i + 1 < text_len && g_tok_lut[(unsigned char)text[i + 1]]) {
                if (blen < 39) buf[blen++] = (char)c;
                i++;
            } else {
                break;
            }
        }
        buf[blen] = '\0';
        if (blen >= 2 && (keep_stopwords || !is_stopword(buf, blen))) {
            blen = stem_token(buf, blen);
            if (blen >= 2) {
                out_hashes[added++] = fnv1a_64(buf, blen);
            }
        }
    }
    return added;
}

static inline uint64_t bigram_hash(uint64_t h1, uint64_t h2) {
    return (h1 * 1099511628211ULL) ^ (h2 + 0x9e3779b97f4a7c15ULL);
}

static int contains_ci(const char *hay, size_t hay_len, const char *needle, size_t needle_len) {
    if (needle_len == 0 || needle_len > hay_len) return 0;
    size_t limit = hay_len - needle_len;
    unsigned char first = g_lower_lut[(unsigned char)needle[0]];
    for (size_t i = 0; i <= limit; i++) {
        if (g_lower_lut[(unsigned char)hay[i]] == first && ascii_strncasecmp(hay + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

/* ---------- UTF-8 & HTML Entity Decoding (Zero GLIBC 2.38 deps) ---------- */
static void sb_put_utf8(StrBuf *sb, uint32_t cp) {
    char tmp[4];
    if (cp == 0 || cp > 0x10FFFF) return;
    if (cp < 0x80) {
        sb_putc(sb, (char)cp);
    } else if (cp < 0x800) {
        tmp[0] = (char)(0xC0 | (cp >> 6));
        tmp[1] = (char)(0x80 | (cp & 0x3F));
        sb_puts(sb, tmp, 2);
    } else if (cp < 0x10000) {
        tmp[0] = (char)(0xE0 | (cp >> 12));
        tmp[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[2] = (char)(0x80 | (cp & 0x3F));
        sb_puts(sb, tmp, 3);
    } else {
        tmp[0] = (char)(0xF0 | (cp >> 18));
        tmp[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        tmp[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[3] = (char)(0x80 | (cp & 0x3F));
        sb_puts(sb, tmp, 4);
    }
}

static size_t decode_entity_at(const char *s, size_t len, StrBuf *out) {
    /* s[0] == '&' */
    size_t end = 1;
    while (end < len && end < 12 && s[end] != ';' && s[end] != '&' && s[end] != '<' && !isspace((unsigned char)s[end])) {
        end++;
    }
    if (end >= len || s[end] != ';') {
        sb_putc(out, '&');
        return 1;
    }
    size_t elen = end - 1;
    const char *e = s + 1;
    if (elen >= 2 && e[0] == '#') {
        uint32_t val = 0;
        if (e[1] == 'x' || e[1] == 'X') {
            for (size_t k = 2; k < elen; k++) {
                char c = e[k];
                val <<= 4;
                if (c >= '0' && c <= '9') val |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') val |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') val |= (uint32_t)(c - 'A' + 10);
                else { sb_puts(out, s, end + 1); return end + 1; }
            }
        } else {
            for (size_t k = 1; k < elen; k++) {
                if (e[k] < '0' || e[k] > '9') { sb_puts(out, s, end + 1); return end + 1; }
                val = val * 10 + (uint32_t)(e[k] - '0');
            }
        }
        sb_put_utf8(out, val);
        return end + 1;
    }
    if (elen == 3 && memcmp(e, "amp", 3) == 0) { sb_putc(out, '&'); return end + 1; }
    if (elen == 2 && memcmp(e, "lt", 2) == 0) { sb_putc(out, '<'); return end + 1; }
    if (elen == 2 && memcmp(e, "gt", 2) == 0) { sb_putc(out, '>'); return end + 1; }
    if (elen == 4 && memcmp(e, "quot", 4) == 0) { sb_putc(out, '"'); return end + 1; }
    if (elen == 4 && memcmp(e, "apos", 4) == 0) { sb_putc(out, '\''); return end + 1; }
    if (elen == 4 && memcmp(e, "nbsp", 4) == 0) { sb_putc(out, ' '); return end + 1; }
    if (elen == 5 && memcmp(e, "mdash", 5) == 0) { sb_put_cstr(out, "—"); return end + 1; }
    if (elen == 5 && memcmp(e, "ndash", 5) == 0) { sb_put_cstr(out, "–"); return end + 1; }
    if (elen == 5 && memcmp(e, "rsquo", 5) == 0) { sb_putc(out, '\''); return end + 1; }
    if (elen == 5 && memcmp(e, "lsquo", 5) == 0) { sb_putc(out, '\''); return end + 1; }
    if (elen == 5 && memcmp(e, "rdquo", 5) == 0) { sb_putc(out, '"'); return end + 1; }
    if (elen == 5 && memcmp(e, "ldquo", 5) == 0) { sb_putc(out, '"'); return end + 1; }
    if (elen == 6 && memcmp(e, "hellip", 6) == 0) { sb_put_cstr(out, "..."); return end + 1; }
    if (elen == 4 && memcmp(e, "copy", 4) == 0) { sb_put_cstr(out, "(c)"); return end + 1; }
    sb_puts(out, s, end + 1);
    return end + 1;
}

static void decode_entities_str(const char *s, size_t len, StrBuf *out) {
    size_t i = 0;
    while (i < len) {
        if (s[i] == '&') {
            i += decode_entity_at(s + i, len - i, out);
        } else {
            sb_putc(out, s[i++]);
        }
    }
}

/* ---------- Single-Pass C HTML Readability & Markdown Extractor ---------- */
static int extract_attr_value(const char *tag, size_t tag_len, const char *attr, char *out, size_t out_cap) {
    size_t alen = strlen(attr);
    for (size_t i = 0; i + alen + 1 < tag_len; i++) {
        if ((i == 0 || isspace((unsigned char)tag[i - 1])) &&
            ascii_strncasecmp(tag + i, attr, alen) == 0) {
            size_t j = i + alen;
            while (j < tag_len && isspace((unsigned char)tag[j])) j++;
            if (j < tag_len && tag[j] == '=') {
                j++;
                while (j < tag_len && isspace((unsigned char)tag[j])) j++;
                if (j >= tag_len) return 0;
                char quote = 0;
                if (tag[j] == '"' || tag[j] == '\'') {
                    quote = tag[j++];
                }
                size_t start = j;
                while (j < tag_len) {
                    if (quote ? (tag[j] == quote) : (isspace((unsigned char)tag[j]) || tag[j] == '>')) break;
                    j++;
                }
                size_t vlen = j - start;
                if (vlen >= out_cap) vlen = out_cap - 1;
                memcpy(out, tag + start, vlen);
                out[vlen] = '\0';
                return (int)vlen;
            }
        }
    }
    return 0;
}

static inline int is_skip_tag(const char *name, size_t len) {
    if (len < 3 || len > 8) return 0;
    unsigned char c0 = g_lower_lut[(unsigned char)name[0]];
    switch (len) {
        case 3: return (c0 == 'n' && ascii_strncasecmp(name, "nav", 3) == 0) ||
                       (c0 == 's' && ascii_strncasecmp(name, "svg", 3) == 0);
        case 4: return c0 == 'f' && ascii_strncasecmp(name, "form", 4) == 0;
        case 5: return (c0 == 's' && ascii_strncasecmp(name, "style", 5) == 0) ||
                       (c0 == 'a' && ascii_strncasecmp(name, "aside", 5) == 0);
        case 6: return (c0 == 's' && (ascii_strncasecmp(name, "script", 6) == 0 || ascii_strncasecmp(name, "select", 6) == 0)) ||
                       (c0 == 'i' && ascii_strncasecmp(name, "iframe", 6) == 0) ||
                       (c0 == 'f' && ascii_strncasecmp(name, "footer", 6) == 0) ||
                       (c0 == 'b' && ascii_strncasecmp(name, "button", 6) == 0) ||
                       (c0 == 'c' && ascii_strncasecmp(name, "canvas", 6) == 0);
        case 8: return (c0 == 'n' && ascii_strncasecmp(name, "noscript", 8) == 0) ||
                       (c0 == 't' && (ascii_strncasecmp(name, "template", 8) == 0 || ascii_strncasecmp(name, "textarea", 8) == 0));
        default: return 0;
    }
}

static inline int is_block_tag(const char *name, size_t len) {
    if (len < 1 || len > 10) return 0;
    unsigned char c0 = g_lower_lut[(unsigned char)name[0]];
    switch (len) {
        case 1: return c0 == 'p';
        case 2: return (c0 == 't' && g_lower_lut[(unsigned char)name[1]] == 'r') ||
                       (c0 == 'u' && g_lower_lut[(unsigned char)name[1]] == 'l') ||
                       (c0 == 'o' && g_lower_lut[(unsigned char)name[1]] == 'l') ||
                       (c0 == 'd' && (g_lower_lut[(unsigned char)name[1]] == 'l' || g_lower_lut[(unsigned char)name[1]] == 't' || g_lower_lut[(unsigned char)name[1]] == 'd')) ||
                       (c0 == 'h' && g_lower_lut[(unsigned char)name[1]] == 'r');
        case 3: return c0 == 'd' && ascii_strncasecmp(name, "div", 3) == 0;
        case 4: return c0 == 'm' && ascii_strncasecmp(name, "main", 4) == 0;
        case 5: return c0 == 't' && ascii_strncasecmp(name, "table", 5) == 0;
        case 6: return c0 == 'h' && ascii_strncasecmp(name, "header", 6) == 0;
        case 7: return (c0 == 's' && ascii_strncasecmp(name, "section", 7) == 0) ||
                       (c0 == 'a' && ascii_strncasecmp(name, "article", 7) == 0);
        case 10: return (c0 == 'b' && ascii_strncasecmp(name, "blockquote", 10) == 0) ||
                        (c0 == 'f' && ascii_strncasecmp(name, "figcaption", 10) == 0);
        default: return 0;
    }
}

static size_t decode_entity_stack(const char *s, size_t len, char *out, size_t *out_len) {
    /* Zero-heap stack HTML entity decoder; out must have >= 16 bytes capacity */
    size_t end = 1;
    while (end < len && end < 12 && s[end] != ';' && s[end] != '&' && s[end] != '<' && !isspace((unsigned char)s[end])) {
        end++;
    }
    if (end >= len || s[end] != ';') {
        out[0] = '&';
        *out_len = 1;
        return 1;
    }
    size_t elen = end - 1;
    const char *e = s + 1;
    if (elen >= 2 && e[0] == '#') {
        uint32_t val = 0;
        if (e[1] == 'x' || e[1] == 'X') {
            for (size_t k = 2; k < elen; k++) {
                char c = e[k];
                val <<= 4;
                if (c >= '0' && c <= '9') val |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') val |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') val |= (uint32_t)(c - 'A' + 10);
                else { memcpy(out, s, end + 1); *out_len = end + 1; return end + 1; }
            }
        } else {
            for (size_t k = 1; k < elen; k++) {
                if (e[k] < '0' || e[k] > '9') { memcpy(out, s, end + 1); *out_len = end + 1; return end + 1; }
                val = val * 10 + (uint32_t)(e[k] - '0');
            }
        }
        if (val == 0 || val > 0x10FFFF) { *out_len = 0; }
        else if (val < 0x80) { out[0] = (char)val; *out_len = 1; }
        else if (val < 0x800) {
            out[0] = (char)(0xC0 | (val >> 6));
            out[1] = (char)(0x80 | (val & 0x3F));
            *out_len = 2;
        } else if (val < 0x10000) {
            out[0] = (char)(0xE0 | (val >> 12));
            out[1] = (char)(0x80 | ((val >> 6) & 0x3F));
            out[2] = (char)(0x80 | (val & 0x3F));
            *out_len = 3;
        } else {
            out[0] = (char)(0xF0 | (val >> 18));
            out[1] = (char)(0x80 | ((val >> 12) & 0x3F));
            out[2] = (char)(0x80 | ((val >> 6) & 0x3F));
            out[3] = (char)(0x80 | (val & 0x3F));
            *out_len = 4;
        }
        return end + 1;
    }
    switch (elen) {
        case 2:
            if (memcmp(e, "lt", 2) == 0) { out[0] = '<'; *out_len = 1; return end + 1; }
            if (memcmp(e, "gt", 2) == 0) { out[0] = '>'; *out_len = 1; return end + 1; }
            break;
        case 3:
            if (memcmp(e, "amp", 3) == 0) { out[0] = '&'; *out_len = 1; return end + 1; }
            break;
        case 4:
            if (memcmp(e, "quot", 4) == 0) { out[0] = '"'; *out_len = 1; return end + 1; }
            if (memcmp(e, "apos", 4) == 0) { out[0] = '\''; *out_len = 1; return end + 1; }
            if (memcmp(e, "nbsp", 4) == 0) { out[0] = ' '; *out_len = 1; return end + 1; }
            if (memcmp(e, "copy", 4) == 0) { memcpy(out, "(c)", 3); *out_len = 3; return end + 1; }
            break;
        case 5:
            if (memcmp(e, "mdash", 5) == 0) { memcpy(out, "\xE2\x80\x94", 3); *out_len = 3; return end + 1; }
            if (memcmp(e, "ndash", 5) == 0) { memcpy(out, "\xE2\x80\x93", 3); *out_len = 3; return end + 1; }
            if (memcmp(e, "rsquo", 5) == 0 || memcmp(e, "lsquo", 5) == 0) { out[0] = '\''; *out_len = 1; return end + 1; }
            if (memcmp(e, "rdquo", 5) == 0 || memcmp(e, "ldquo", 5) == 0) { out[0] = '"'; *out_len = 1; return end + 1; }
            break;
        case 6:
            if (memcmp(e, "hellip", 6) == 0) { memcpy(out, "...", 3); *out_len = 3; return end + 1; }
            break;
    }
    memcpy(out, s, end + 1);
    *out_len = end + 1;
    return end + 1;
}

static void append_newline_guard(StrBuf *sb, int want_double) {
    while (sb->len > 0 && (sb->data[sb->len - 1] == ' ' || sb->data[sb->len - 1] == '\t')) {
        sb->len--;
    }
    sb->data[sb->len] = '\0';
    if (sb->len == 0) return;
    int nl = 0;
    size_t p = sb->len;
    while (p > 0 && sb->data[p - 1] == '\n') { nl++; p--; }
    int target = want_double ? 2 : 1;
    while (nl < target) {
        sb_putc(sb, '\n');
        nl++;
    }
}

typedef struct {
    StrBuf title;
    StrBuf meta_desc;
    StrBuf author;
    StrBuf og_image;
    StrBuf markdown;
    StrBuf plain;
    StrBuf headings_joined;
    StrBuf links_joined;
    int heading_count;
    int link_count;
    int word_count;
} HtmlExtractResult;

static void c_extract_html(const char *html, size_t html_len, size_t max_chars, HtmlExtractResult *res) {
    sb_init(&res->title, 256);
    sb_init(&res->meta_desc, 512);
    sb_init(&res->author, 128);
    sb_init(&res->og_image, 256);
    size_t init_out = html_len < 65536 ? html_len / 2 + 256 : (max_chars < 65536 ? max_chars + 1024 : 65536);
    sb_init(&res->markdown, init_out);
    sb_init(&res->plain, init_out);
    sb_init(&res->headings_joined, 512);
    sb_init(&res->links_joined, 2048);
    res->heading_count = 0;
    res->link_count = 0;
    res->word_count = 0;

    int skip_depth = 0;
    char skip_raw_tag[16] = {0};
    size_t skip_raw_len = 0;
    int in_title = 0;
    int in_pre = 0;
    int in_code = 0;
    int in_heading = 0;
    int in_anchor = 0;
    char cur_href[512] = {0};
    StrBuf cur_heading;
    StrBuf cur_anchor_text;
    sb_init(&cur_heading, 256);
    sb_init(&cur_anchor_text, 256);

    size_t scan_end = html_len;
    size_t i = 0;
    while (i < scan_end) {
        if (skip_raw_len > 0) {
            /* SIMD memchr jump straight to next '<' inside <script>/<style> */
            const char *lt = (const char *)memchr(html + i, '<', scan_end - i);
            if (!lt) break;
            i = (size_t)(lt - html);
            if (i + 2 + skip_raw_len <= scan_end && html[i + 1] == '/' &&
                ascii_strncasecmp(html + i + 2, skip_raw_tag, skip_raw_len) == 0) {
                size_t k = i + 2 + skip_raw_len;
                if (k >= scan_end || !isalpha((unsigned char)html[k])) {
                    const char *gt = (const char *)memchr(html + k, '>', scan_end - k);
                    i = gt ? (size_t)(gt - html) + 1 : scan_end;
                    skip_raw_tag[0] = '\0';
                    skip_raw_len = 0;
                    if (skip_depth > 0) skip_depth--;
                    continue;
                }
            }
            i++;
            continue;
        }

        if (html[i] == '<') {
            /* HTML Comment: fast memchr jump to '>' */
            if (i + 3 < scan_end && html[i + 1] == '!' && html[i + 2] == '-' && html[i + 3] == '-') {
                size_t cend = i + 4;
                while (cend + 2 < scan_end) {
                    const char *gt = (const char *)memchr(html + cend + 2, '>', scan_end - (cend + 2));
                    if (!gt) { cend = scan_end; break; }
                    size_t gpos = (size_t)(gt - html);
                    if (html[gpos - 1] == '-' && html[gpos - 2] == '-') {
                        cend = gpos + 1;
                        break;
                    }
                    cend = gpos + 1;
                }
                i = cend;
                continue;
            }

            /* Find closing '>' (fast memchr for closing tags which never contain quotes) */
            size_t tag_end = i + 1;
            if (tag_end < scan_end && html[tag_end] == '/') {
                const char *gt = (const char *)memchr(html + tag_end + 1, '>', scan_end - (tag_end + 1));
                tag_end = gt ? (size_t)(gt - html) : scan_end;
            } else {
                char q = 0;
                while (tag_end < scan_end) {
                    char c = html[tag_end];
                    if (q) {
                        const char *qe = (const char *)memchr(html + tag_end, q, scan_end - tag_end);
                        if (!qe) { tag_end = scan_end; break; }
                        tag_end = (size_t)(qe - html) + 1;
                        q = 0;
                        continue;
                    } else {
                        if (c == '"' || c == '\'') q = c;
                        else if (c == '>') break;
                    }
                    tag_end++;
                }
            }
            if (tag_end >= scan_end) break;

            const char *tag_inner = html + i + 1;
            size_t tag_inner_len = tag_end - (i + 1);
            int is_closing = 0;
            size_t p = 0;
            while (p < tag_inner_len && (tag_inner[p] == ' ' || tag_inner[p] == '\t' || tag_inner[p] == '\n' || tag_inner[p] == '\r')) p++;
            if (p < tag_inner_len && tag_inner[p] == '/') {
                is_closing = 1;
                p++;
            }
            size_t name_start = p;
            while (p < tag_inner_len && (g_alnum_lut[(unsigned char)tag_inner[p]] || tag_inner[p] == '-')) p++;
            const char *tname = tag_inner + name_start;
            size_t tlen = p - name_start;
            int self_closing = (tag_inner_len > 0 && tag_inner[tag_inner_len - 1] == '/');

            if (tlen > 0) {
                if (!is_closing && tlen == 4 && ascii_strncasecmp(tname, "meta", 4) == 0) {
                    char mname[64] = {0}, mprop[64] = {0}, mcontent[512] = {0};
                    extract_attr_value(tag_inner, tag_inner_len, "name", mname, sizeof(mname));
                    extract_attr_value(tag_inner, tag_inner_len, "property", mprop, sizeof(mprop));
                    int clen = extract_attr_value(tag_inner, tag_inner_len, "content", mcontent, sizeof(mcontent));
                    if (clen > 0) {
                        if ((ascii_strncasecmp(mprop, "og:title", 8) == 0 || ascii_strncasecmp(mname, "twitter:title", 13) == 0) && res->title.len == 0) {
                            decode_entities_str(mcontent, (size_t)clen, &res->title);
                        } else if ((ascii_strncasecmp(mname, "description", 11) == 0 || ascii_strncasecmp(mprop, "og:description", 14) == 0) && res->meta_desc.len == 0) {
                            decode_entities_str(mcontent, (size_t)clen, &res->meta_desc);
                        } else if (ascii_strncasecmp(mname, "author", 6) == 0 && res->author.len == 0) {
                            decode_entities_str(mcontent, (size_t)clen, &res->author);
                        } else if ((ascii_strncasecmp(mprop, "og:image", 8) == 0 || ascii_strncasecmp(mname, "twitter:image", 13) == 0) && res->og_image.len == 0) {
                            decode_entities_str(mcontent, (size_t)clen, &res->og_image);
                        }
                    }
                } else if (tlen == 1 && (tname[0] == 'a' || tname[0] == 'A')) {
                    if (!is_closing && !self_closing && res->link_count < 90) {
                        int hlen = extract_attr_value(tag_inner, tag_inner_len, "href", cur_href, sizeof(cur_href));
                        if (hlen > 0 && cur_href[0] != '#' &&
                            ascii_strncasecmp(cur_href, "javascript:", 11) != 0 &&
                            ascii_strncasecmp(cur_href, "mailto:", 7) != 0 &&
                            ascii_strncasecmp(cur_href, "tel:", 4) != 0) {
                            in_anchor = 1;
                            cur_anchor_text.len = 0;
                            cur_anchor_text.data[0] = '\0';
                        } else {
                            in_anchor = 0;
                        }
                    } else if (is_closing && in_anchor) {
                        if (cur_href[0] != '\0' && res->link_count < 90) {
                            if (res->links_joined.len > 0) sb_putc(&res->links_joined, '\n');
                            /* Zero-malloc stack entity decode for href */
                            size_t hlen = strlen(cur_href);
                            size_t hk = 0;
                            while (hk < hlen) {
                                if (cur_href[hk] == '&') {
                                    char eb[24];
                                    size_t el = 0;
                                    hk += decode_entity_stack(cur_href + hk, hlen - hk, eb, &el);
                                    for (size_t z = 0; z < el; z++) {
                                        if (eb[z] != '\t' && eb[z] != '\n' && eb[z] != '\r') sb_putc(&res->links_joined, eb[z]);
                                    }
                                } else {
                                    char hc = cur_href[hk++];
                                    if (hc != '\t' && hc != '\n' && hc != '\r') sb_putc(&res->links_joined, hc);
                                }
                            }
                            sb_putc(&res->links_joined, '\t');
                            sb_puts(&res->links_joined, cur_anchor_text.data, cur_anchor_text.len);
                            res->link_count++;
                        }
                        in_anchor = 0;
                        cur_href[0] = '\0';
                    }
                } else if (tlen == 5 && ascii_strncasecmp(tname, "title", 5) == 0) {
                    in_title = !is_closing;
                } else if (is_skip_tag(tname, tlen)) {
                    if (!is_closing && !self_closing) {
                        skip_depth++;
                        if ((tlen == 6 && ascii_strncasecmp(tname, "script", 6) == 0) ||
                            (tlen == 5 && ascii_strncasecmp(tname, "style", 5) == 0)) {
                            memcpy(skip_raw_tag, tname, tlen);
                            skip_raw_tag[tlen] = '\0';
                            skip_raw_len = tlen;
                        }
                    } else if (is_closing && skip_depth > 0) {
                        skip_depth--;
                    }
                } else if (skip_depth == 0) {
                    if (tlen == 2 && (tname[0] == 'h' || tname[0] == 'H') && tname[1] >= '1' && tname[1] <= '6') {
                        int lvl = tname[1] - '0';
                        if (!is_closing) {
                            in_heading = lvl;
                            cur_heading.len = 0;
                            cur_heading.data[0] = '\0';
                            append_newline_guard(&res->markdown, 1);
                            for (int h = 0; h < lvl; h++) sb_putc(&res->markdown, '#');
                            sb_putc(&res->markdown, ' ');
                            append_newline_guard(&res->plain, 1);
                        } else {
                            if (in_heading > 0 && cur_heading.len > 1 && res->heading_count < 20) {
                                if (res->headings_joined.len > 0) sb_putc(&res->headings_joined, '\n');
                                sb_puts(&res->headings_joined, cur_heading.data, cur_heading.len);
                                res->heading_count++;
                            }
                            in_heading = 0;
                            append_newline_guard(&res->markdown, 1);
                            append_newline_guard(&res->plain, 1);
                        }
                    } else if (tlen == 3 && ascii_strncasecmp(tname, "pre", 3) == 0) {
                        if (!is_closing) {
                            in_pre = 1;
                            append_newline_guard(&res->markdown, 1);
                            sb_put_cstr(&res->markdown, "```\n");
                        } else if (in_pre) {
                            in_pre = 0;
                            append_newline_guard(&res->markdown, 0);
                            sb_put_cstr(&res->markdown, "```\n\n");
                        }
                    } else if (tlen == 4 && ascii_strncasecmp(tname, "code", 4) == 0 && !in_pre) {
                        if (!is_closing) {
                            in_code = 1;
                            sb_putc(&res->markdown, '`');
                        } else if (in_code) {
                            in_code = 0;
                            sb_putc(&res->markdown, '`');
                        }
                    } else if (tlen == 2 && ascii_strncasecmp(tname, "li", 2) == 0) {
                        if (!is_closing) {
                            append_newline_guard(&res->markdown, 0);
                            sb_put_cstr(&res->markdown, "- ");
                            append_newline_guard(&res->plain, 0);
                        } else {
                            append_newline_guard(&res->markdown, 0);
                            append_newline_guard(&res->plain, 0);
                        }
                    } else if (tlen == 2 && ascii_strncasecmp(tname, "br", 2) == 0) {
                        sb_putc(&res->markdown, '\n');
                        sb_putc(&res->plain, '\n');
                    } else if (is_block_tag(tname, tlen)) {
                        append_newline_guard(&res->markdown, 1);
                        append_newline_guard(&res->plain, 1);
                    }
                }
            }
            i = tag_end + 1;
            continue;
        }

        /* Text node */
        if (in_title) {
            if (html[i] == '&') {
                char dec_buf[24];
                size_t dlen = 0;
                i += decode_entity_stack(html + i, scan_end - i, dec_buf, &dlen);
                sb_puts(&res->title, dec_buf, dlen);
            } else {
                int psp = (res->title.len == 0 || res->title.data[res->title.len - 1] == ' ');
                size_t run = g_html_text_scan(html + i, scan_end - i, psp);
                if (run > 0) {
                    sb_puts(&res->title, html + i, run);
                    i += run;
                } else {
                    while (i < scan_end && (html[i] == ' ' || html[i] == '\n' || html[i] == '\r' || html[i] == '\t')) i++;
                    if (res->title.len > 0 && res->title.data[res->title.len - 1] != ' ') {
                        sb_putc(&res->title, ' ');
                    }
                }
            }
            continue;
        }

        if (skip_depth > 0 || res->markdown.len >= max_chars + 1024) {
            if (!in_anchor || cur_anchor_text.len >= 120) {
                /* Fast SIMD memchr skip straight to next '<' */
                const char *lt = (const char *)memchr(html + i, '<', scan_end - i);
                i = lt ? (size_t)(lt - html) : scan_end;
                continue;
            }
            if (html[i] == '&') {
                char dec_buf[24];
                size_t dlen = 0;
                i += decode_entity_stack(html + i, scan_end - i, dec_buf, &dlen);
                sb_puts(&cur_anchor_text, dec_buf, dlen);
            } else {
                int psp = (cur_anchor_text.len == 0 || cur_anchor_text.data[cur_anchor_text.len - 1] == ' ');
                size_t run = g_html_text_scan(html + i, scan_end - i, psp);
                if (run > 0) {
                    size_t take = run;
                    if (cur_anchor_text.len + take > 120) take = 120 - cur_anchor_text.len;
                    sb_puts(&cur_anchor_text, html + i, take);
                    i += run;
                } else {
                    while (i < scan_end && (html[i] == ' ' || html[i] == '\n' || html[i] == '\r' || html[i] == '\t')) i++;
                    if (cur_anchor_text.len > 0 && cur_anchor_text.data[cur_anchor_text.len - 1] != ' ') {
                        sb_putc(&cur_anchor_text, ' ');
                    }
                }
            }
            continue;
        }

        if (html[i] == '&') {
            char dec_buf[24];
            size_t dlen = 0;
            size_t adv = decode_entity_stack(html + i, scan_end - i, dec_buf, &dlen);
            if (dlen > 0) {
                sb_puts(&res->markdown, dec_buf, dlen);
                sb_puts(&res->plain, dec_buf, dlen);
                if (in_heading && cur_heading.len < 180) sb_puts(&cur_heading, dec_buf, dlen);
                if (in_anchor && cur_anchor_text.len < 120) sb_puts(&cur_anchor_text, dec_buf, dlen);
            }
            i += adv;
            continue;
        }

        if (in_pre) {
            /* Bulk-scan up to next '<' or '&' inside <pre> */
            size_t start = i;
            while (i < scan_end && html[i] != '<' && html[i] != '&') i++;
            size_t rlen = i - start;
            if (rlen > 0) {
                sb_puts(&res->markdown, html + start, rlen);
                sb_puts(&res->plain, html + start, rlen);
            }
            continue;
        }

        /* Full-sentence AVX2/LUT bulk copy (only stops on <, &, \n, \r, \t, or consecutive spaces) */
        int prev_sp = (res->markdown.len == 0 ||
                       res->markdown.data[res->markdown.len - 1] == ' ' ||
                       res->markdown.data[res->markdown.len - 1] == '\n');
        size_t run = g_html_text_scan(html + i, scan_end - i, prev_sp);
        if (run > 0) {
            sb_puts(&res->markdown, html + i, run);
            sb_puts(&res->plain, html + i, run);
            if (in_heading && cur_heading.len < 180) {
                size_t take = (cur_heading.len + run > 180) ? (180 - cur_heading.len) : run;
                sb_puts(&cur_heading, html + i, take);
            }
            if (in_anchor && cur_anchor_text.len < 120) {
                size_t take = (cur_anchor_text.len + run > 120) ? (120 - cur_anchor_text.len) : run;
                sb_puts(&cur_anchor_text, html + i, take);
            }
            i += run;
        } else {
            /* Collapse contiguous whitespace run in one shot */
            while (i < scan_end) {
                char ws = html[i];
                if (ws == ' ' || ws == '\n' || ws == '\r' || ws == '\t') i++;
                else break;
            }
            if (res->markdown.len > 0 &&
                res->markdown.data[res->markdown.len - 1] != ' ' &&
                res->markdown.data[res->markdown.len - 1] != '\n') {
                sb_putc(&res->markdown, ' ');
            }
            if (res->plain.len > 0 &&
                res->plain.data[res->plain.len - 1] != ' ' &&
                res->plain.data[res->plain.len - 1] != '\n') {
                sb_putc(&res->plain, ' ');
            }
            if (in_heading && cur_heading.len > 0 && cur_heading.data[cur_heading.len - 1] != ' ' && cur_heading.len < 180) {
                sb_putc(&cur_heading, ' ');
            }
            if (in_anchor && cur_anchor_text.len > 0 && cur_anchor_text.data[cur_anchor_text.len - 1] != ' ' && cur_anchor_text.len < 120) {
                sb_putc(&cur_anchor_text, ' ');
            }
        }
    }

    sb_free(&cur_heading);
    sb_free(&cur_anchor_text);

    /* Trim trailing whitespace & apply max_chars */
    if (res->markdown.len > max_chars) {
        res->markdown.len = max_chars;
        res->markdown.data[max_chars] = '\0';
    }
    if (res->plain.len > max_chars) {
        res->plain.len = max_chars;
        res->plain.data[max_chars] = '\0';
    }
    while (res->title.len > 0 && isspace((unsigned char)res->title.data[res->title.len - 1])) {
        res->title.data[--res->title.len] = '\0';
    }

    /* Fast word count on plain text */
    int in_w = 0;
    const char *pd = res->plain.data;
    size_t plen = res->plain.len;
    for (size_t k = 0; k < plen; k++) {
        unsigned char c = (unsigned char)pd[k];
        int ws = (c == ' ' || c == '\n' || c == '\r' || c == '\t');
        if (!ws && !in_w) { res->word_count++; in_w = 1; }
        else if (ws) { in_w = 0; }
    }
}

/* ---------- Fast Zero-Alloc Hash Tokenizer for BM25F Ranking ---------- */
typedef struct {
    uint64_t *hashes;
    size_t count;
    size_t cap;
} HashArena;

static int ha_init(HashArena *ha, size_t cap) {
    ha->hashes = (uint64_t *)malloc(cap * sizeof(uint64_t));
    ha->count = 0;
    ha->cap = ha->hashes ? cap : 0;
    return ha->hashes != NULL;
}

static void ha_free(HashArena *ha) {
    free(ha->hashes);
    ha->hashes = NULL;
    ha->count = 0;
    ha->cap = 0;
}

static size_t tokenize_hashes_into(const char *text, size_t text_len, HashArena *arena, size_t max_tokens, int keep_stopwords) {
    char buf[48];
    size_t i = 0;
    size_t added = 0;
    while (i < text_len && added < max_tokens && arena->count < arena->cap) {
        while (i < text_len && !is_tok_char((unsigned char)text[i])) i++;
        if (i >= text_len) break;
        size_t blen = 0;
        while (i < text_len) {
            unsigned char c = (unsigned char)text[i];
            if (is_tok_char(c)) {
                if (blen < 39) buf[blen++] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c;
                i++;
            } else if ((c == '.' || c == '-') && i + 1 < text_len && is_tok_char((unsigned char)text[i + 1])) {
                if (blen < 39) buf[blen++] = (char)c;
                i++;
            } else {
                break;
            }
        }
        buf[blen] = '\0';
        if (blen >= 2 && (keep_stopwords || !is_stopword(buf, blen))) {
            blen = stem_token(buf, blen);
            if (blen >= 2) {
                arena->hashes[arena->count++] = fnv1a_64(buf, blen);
                added++;
            }
        }
    }
    return added;
}

static int count_slice_hits(const uint64_t *arr, size_t n, uint64_t h) {
    int c = 0;
    for (size_t i = 0; i < n; i++) {
        if (arr[i] == h) c++;
    }
    return c;
}


typedef struct {
    uint32_t keys[128];
    uint8_t bits[128];
    int count;
} TrigramSet;

static void tg_build(TrigramSet *set, const char *s, size_t len) {
    memset(set, 0, sizeof(*set));
    char clean[512];
    size_t clen = 0;
    int prev_space = 1;
    for (size_t i = 0; i < len && clen < 510; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            clean[clen++] = (char)c;
            prev_space = 0;
        } else if (!prev_space) {
            clean[clen++] = ' ';
            prev_space = 1;
        }
    }
    for (size_t i = 0; i + 2 < clen && set->count < 48; i++) {
        if (clean[i] == ' ' && clean[i + 2] == ' ') continue;
        uint32_t tg = ((uint32_t)(unsigned char)clean[i] << 16) |
                      ((uint32_t)(unsigned char)clean[i + 1] << 8) |
                      (uint32_t)(unsigned char)clean[i + 2];
        uint32_t slot = ((tg * 2654435761u) >> 25) & 127u;
        while (set->keys[slot] != 0u) {
            if (set->keys[slot] == tg) goto next_tg;
            slot = (slot + 1u) & 127u;
        }
        set->keys[slot] = tg;
        set->bits[slot] = (uint8_t)set->count;
        set->count++;
    next_tg:;
    }
}

static double tg_recall(const TrigramSet *set, const char *text, size_t len) {
    if (set->count <= 0 || !text || len < 3) return 0.0;
    size_t lim = len > 420 ? 420 : len;
    uint64_t hit_mask = 0;
    uint32_t w = 0;
    int wlen = 0;
    int prev_space = 1;
    for (size_t i = 0; i < lim; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c >= 'A' && c <= 'Z') c += 32;
        unsigned char ch;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            ch = c;
            prev_space = 0;
        } else if (!prev_space) {
            ch = ' ';
            prev_space = 1;
        } else {
            continue;
        }
        w = ((w << 8) | (uint32_t)ch) & 0xFFFFFFu;
        if (++wlen >= 3) {
            if (!(((w >> 16) == ' ') && ((w & 0xFFu) == ' '))) {
                uint32_t slot = ((w * 2654435761u) >> 25) & 127u;
                while (set->keys[slot] != 0u) {
                    if (set->keys[slot] == w) {
                        hit_mask |= (1ULL << set->bits[slot]);
                        break;
                    }
                    slot = (slot + 1u) & 127u;
                }
            }
        }
    }
    int hits = __builtin_popcountll(hit_mask);
    return (double)hits / (double)set->count;
}

/* ---------- C99 Phonetic Consonant-Skeleton & Cross-Lingual EN<->ID Helpers ---------- */
static uint64_t phonetic_skeleton_hash(const char *tok, size_t len) {
    if (len < 4) return 0ULL;
    for (size_t i = 0; i < len; i++) {
        if (tok[i] >= '0' && tok[i] <= '9') return 0ULL;
    }
    char skel[40];
    size_t slen = 0;
    for (size_t i = 0; i < len && slen < 38; i++) {
        char c = tok[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
        if (c < 'a' || c > 'z') continue;
        /* Indonesian/English digraph normalizations */
        if (c == 'd' && i + 1 < len && (tok[i + 1] == 'j' || tok[i + 1] == 'J')) {
            c = 'j';
            i++;
        } else if (c == 'o' && i + 1 < len && (tok[i + 1] == 'e' || tok[i + 1] == 'E')) {
            c = 'u';
            i++;
        } else if (c == 'p' && i + 1 < len && (tok[i + 1] == 'h' || tok[i + 1] == 'H')) {
            c = 'f';
            i++;
        } else if (c == 'c' && i + 1 < len && (tok[i + 1] == 'h' || tok[i + 1] == 'H')) {
            c = 'c';
            i++;
        } else {
            if (c == 'c' || c == 'q') c = 'k';
            else if (c == 'v') c = 'f';
            else if (c == 'z') c = 's';
        }
        int is_vowel = (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y');
        if (slen > 0 && is_vowel) continue;
        if (slen > 0 && skel[slen - 1] == c) continue;
        skel[slen++] = c;
    }
    if (slen < 3) return 0ULL;
    return fnv1a_64(skel, slen);
}

typedef struct {
    const char *a;
    const char *b;
} XlingPair;

static const XlingPair XLING_EN_ID[] = {
    {"harga", "price"}, {"cuaca", "weather"}, {"suhu", "temperatur"},
    {"saham", "stock"}, {"berita", "new"}, {"kereta", "train"},
    {"cepat", "speed"}, {"terbaru", "latest"}, {"daftar", "list"},
    {"jadwal", "schedul"}, {"resep", "recip"}, {"obat", "medicin"},
    {"mobil", "car"}, {"motor", "motorcycl"}, {"emas", "gold"},
    {"kurs", "rate"}, {"film", "movi"}, {"toko", "store"},
    {"ulasan", "review"}, {"spesifikas", "spec"}, {"kota", "city"},
    {"negara", "country"}, {"pajak", "tax"}, {"tiket", "ticket"},
    {"wisata", "travel"}, {"makanan", "food"}, {"minuman", "drink"},
    {"rokok", "cigarett"}, {"kesehatan", "health"}, {"pendidikan", "educat"},
    {"ekonomi", "economy"}, {"olahraga", "sport"}, {"teknologi", "technology"},
    {"pemerintah", "govern"}, {"sejarah", "history"}, {"arti", "mean"},
    {"definisi", "definit"}, {"terjemahan", "translat"}, {"bandara", "airport"},
    {"gaji", "salary"}, {"beasiswa", "scholarship"}, {"gempa", "earthquak"},
    {"ramalan", "forecast"}, {"perusahaan", "company"}, {"pendiri", "founder"},
    {"alamat", "address"}, {"peta", "map"}, {"nilai", "value"},
    {"perbandingan", "comparison"}, {"panduan", "guide"},
    {NULL, NULL}
};

static size_t collect_phonetic_hashes(const char *text, size_t text_len, uint64_t *out, size_t max_out) {
    char buf[48];
    size_t i = 0, cnt = 0;
    while (i < text_len && cnt < max_out) {
        while (i < text_len && !is_tok_char((unsigned char)text[i])) i++;
        if (i >= text_len) break;
        size_t blen = 0;
        while (i < text_len && is_tok_char((unsigned char)text[i])) {
            unsigned char c = (unsigned char)text[i++];
            if (blen < 39) buf[blen++] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c;
        }
        buf[blen] = '\0';
        if (blen >= 4 && !is_stopword(buf, blen)) {
            uint64_t ph = phonetic_skeleton_hash(buf, blen);
            if (ph != 0ULL) {
                int dup = 0;
                for (size_t k = 0; k < cnt; k++) {
                    if (out[k] == ph) { dup = 1; break; }
                }
                if (!dup) out[cnt++] = ph;
            }
        }
    }
    return cnt;
}

static size_t collect_xling_query_hashes(const char *query, size_t qlen, uint64_t *out, size_t max_out) {
    TokenVec qtv;
    tv_init(&qtv);
    tokenize_into(query, qlen, &qtv, 24, 0);
    size_t cnt = 0;
    for (size_t i = 0; i < qtv.count && cnt < max_out; i++) {
        const char *tok = qtv.items[i].text;
        size_t tlen = qtv.items[i].len;
        for (int p = 0; XLING_EN_ID[p].a != NULL && cnt < max_out; p++) {
            const char *match = NULL;
            size_t alen = strlen(XLING_EN_ID[p].a);
            size_t blen = strlen(XLING_EN_ID[p].b);
            if ((tlen == alen && memcmp(tok, XLING_EN_ID[p].a, alen) == 0) ||
                (alen >= 5 && tlen >= alen && memcmp(tok, XLING_EN_ID[p].a, alen) == 0)) {
                match = XLING_EN_ID[p].b;
            } else if ((tlen == blen && memcmp(tok, XLING_EN_ID[p].b, blen) == 0) ||
                       (blen >= 5 && tlen >= blen && memcmp(tok, XLING_EN_ID[p].b, blen) == 0)) {
                match = XLING_EN_ID[p].a;
            }
            if (match) {
                char stem_buf[48];
                size_t mlen = strlen(match);
                if (mlen > 39) mlen = 39;
                memcpy(stem_buf, match, mlen);
                stem_buf[mlen] = '\0';
                mlen = stem_token(stem_buf, mlen);
                uint64_t h = fnv1a_64(stem_buf, mlen);
                int dup = 0;
                for (size_t k = 0; k < cnt; k++) {
                    if (out[k] == h) { dup = 1; break; }
                }
                if (!dup) out[cnt++] = h;
            }
        }
    }
    tv_free(&qtv);
    return cnt;
}

/* ---------- 64-bit SimHash Fingerprint (Weighted Unigrams + Bigrams, Zero-Heap + AVX2) ---------- */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static uint64_t simhash64_from_hashes_avx2(const uint64_t *hashes, size_t cnt) {
    /* Accumulate all 64 bit weights in 4 x __m256i (16 x int16 each = 64 lanes in registers) */
    const __m256i bits = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)0x8000
    );
    const __m256i w2_sub = _mm256_set1_epi16(2);
    const __m256i w2_add = _mm256_set1_epi16(4);
    const __m256i w3_sub = _mm256_set1_epi16(3);
    const __m256i w3_add = _mm256_set1_epi16(6);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();

    for (size_t i = 0; i < cnt; i++) {
        uint64_t h = hashes[i];
        __m256i m0 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)(h & 0xFFFFu)), bits), bits);
        __m256i m1 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((h >> 16) & 0xFFFFu)), bits), bits);
        __m256i m2 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((h >> 32) & 0xFFFFu)), bits), bits);
        __m256i m3 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((h >> 48) & 0xFFFFu)), bits), bits);
        a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(_mm256_and_si256(m0, w2_add), w2_sub));
        a1 = _mm256_add_epi16(a1, _mm256_sub_epi16(_mm256_and_si256(m1, w2_add), w2_sub));
        a2 = _mm256_add_epi16(a2, _mm256_sub_epi16(_mm256_and_si256(m2, w2_add), w2_sub));
        a3 = _mm256_add_epi16(a3, _mm256_sub_epi16(_mm256_and_si256(m3, w2_add), w2_sub));

        if (i + 1 < cnt) {
            uint64_t bh = bigram_hash(h, hashes[i + 1]);
            __m256i b0 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)(bh & 0xFFFFu)), bits), bits);
            __m256i b1 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((bh >> 16) & 0xFFFFu)), bits), bits);
            __m256i b2 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((bh >> 32) & 0xFFFFu)), bits), bits);
            __m256i b3 = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)((bh >> 48) & 0xFFFFu)), bits), bits);
            a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(_mm256_and_si256(b0, w3_add), w3_sub));
            a1 = _mm256_add_epi16(a1, _mm256_sub_epi16(_mm256_and_si256(b1, w3_add), w3_sub));
            a2 = _mm256_add_epi16(a2, _mm256_sub_epi16(_mm256_and_si256(b2, w3_add), w3_sub));
            a3 = _mm256_add_epi16(a3, _mm256_sub_epi16(_mm256_and_si256(b3, w3_add), w3_sub));
        }
    }

    int16_t out[64];
    _mm256_storeu_si256((__m256i *)(out + 0), a0);
    _mm256_storeu_si256((__m256i *)(out + 16), a1);
    _mm256_storeu_si256((__m256i *)(out + 32), a2);
    _mm256_storeu_si256((__m256i *)(out + 48), a3);
    uint64_t fp = 0ULL;
    for (int b = 0; b < 64; b++) {
        if (out[b] > 0) fp |= (1ULL << b);
    }
    return fp;
}
#endif

static uint64_t simhash64_from_hashes_scalar(const uint64_t *hashes, size_t cnt) {
    int acc[64];
    memset(acc, 0, sizeof(acc));
    for (size_t i = 0; i < cnt; i++) {
        uint64_t h = hashes[i];
        for (int b = 0; b < 64; b++) {
            acc[b] += ((h >> b) & 1ULL) ? 2 : -2;
        }
        if (i + 1 < cnt) {
            uint64_t bh = bigram_hash(h, hashes[i + 1]);
            for (int b = 0; b < 64; b++) {
                acc[b] += ((bh >> b) & 1ULL) ? 3 : -3;
            }
        }
    }
    uint64_t fp = 0ULL;
    for (int b = 0; b < 64; b++) {
        if (acc[b] > 0) fp |= (1ULL << b);
    }
    return fp;
}

static inline uint64_t simhash64_from_hashes(const uint64_t *hashes, size_t cnt) {
    if (cnt == 0) return 0ULL;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (g_html_text_scan == html_text_scan_avx2) {
        return simhash64_from_hashes_avx2(hashes, cnt);
    }
#endif
    return simhash64_from_hashes_scalar(hashes, cnt);
}

static uint64_t c_simhash64(const char *text, size_t len) {
    if (!text || len == 0) return 0ULL;
    uint64_t hashes[180];
    size_t cnt = tokenize_hashes_buf(text, len, hashes, 180, 0);
    if (cnt == 0) {
        cnt = tokenize_hashes_buf(text, len, hashes, 64, 1);
    }
    return simhash64_from_hashes(hashes, cnt);
}

static inline int hamming_dist64(uint64_t a, uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

/* ---------- Okapi BM25F + Bigram Proximity + Fuzzy/Phonetic/Cross-Lingual + MMR Ranker ---------- */
typedef struct {
    int orig_index;
    const char *title;
    size_t title_len;
    const char *url;
    size_t url_len;
    const char *domain;
    size_t domain_len;
    uint64_t domain_hash;
    const char *snippet;
    size_t snippet_len;
    const char *content;
    size_t content_len;
    double rrf_score;
    int source_count;
    double authority;
    double recency;

    size_t t_off, t_len;
    size_t u_off, u_len;
    size_t s_off, s_len;
    size_t c_off, c_len;
    uint64_t sig_hashes[16];
    uint64_t sig_bloom;
    int sig_count;

    float w_tf[32];
    uint32_t match_mask;
    uint32_t title_mask;

    double bm25_score;
    double phrase_score;
    double fuzzy_score;
    double phonetic_score;
    double xling_score;
    double coverage;
    double final_score;
    double mmr_max_sim;
    int mmr_same_dom;
    int selected;
} CandDoc;

static inline int dom_ends_with(const char *d, size_t dlen, const char *suf, size_t slen) {
    if (dlen < slen) return 0;
    if (dlen > slen && d[dlen - slen - 1] != '.') return 0;
    return ascii_strncasecmp(d + dlen - slen, suf, slen) == 0;
}

static double domain_prior(const char *domain, size_t dlen) {
    if (!domain || dlen < 4) return 0.0;
    if (dlen >= 5 && (domain[0] == 'd' || domain[0] == 'D') && ascii_strncasecmp(domain, "docs.", 5) == 0) {
        return 0.14;
    }
    /* Fast O(1) TLD dispatch on last 3-4 chars (avoids 25x contains_ci scans) */
    unsigned char last = g_lower_lut[(unsigned char)domain[dlen - 1]];
    if (last == 'g' && dlen >= 4 && domain[dlen - 4] == '.' &&
        g_lower_lut[(unsigned char)domain[dlen - 3]] == 'o' && g_lower_lut[(unsigned char)domain[dlen - 2]] == 'r') {
        /* .org */
        if (dom_ends_with(domain, dlen, "wikipedia.org", 13) ||
            dom_ends_with(domain, dlen, "developer.mozilla.org", 21) ||
            dom_ends_with(domain, dlen, "arxiv.org", 9) ||
            dom_ends_with(domain, dlen, "python.org", 10) ||
            dom_ends_with(domain, dlen, "nodejs.org", 10) ||
            dom_ends_with(domain, dlen, "rust-lang.org", 13) ||
            dom_ends_with(domain, dlen, "duckdb.org", 10) ||
            dom_ends_with(domain, dlen, "w3.org", 6) ||
            dom_ends_with(domain, dlen, "ietf.org", 8)) return 0.14;
        return 0.0;
    }
    if (last == 'm' && dlen >= 4 && domain[dlen - 4] == '.' &&
        g_lower_lut[(unsigned char)domain[dlen - 3]] == 'c' && g_lower_lut[(unsigned char)domain[dlen - 2]] == 'o') {
        /* .com */
        if (dom_ends_with(domain, dlen, "github.com", 10) ||
            dom_ends_with(domain, dlen, "stackoverflow.com", 17) ||
            dom_ends_with(domain, dlen, "cloudflare.com", 14) ||
            dom_ends_with(domain, dlen, "anthropic.com", 13) ||
            dom_ends_with(domain, dlen, "openai.com", 10) ||
            dom_ends_with(domain, dlen, "google.com", 10) ||
            dom_ends_with(domain, dlen, "microsoft.com", 13)) return 0.14;
        if (dom_ends_with(domain, dlen, "youtube.com", 11)) return -0.08;
        if (dom_ends_with(domain, dlen, "quora.com", 9) ||
            dom_ends_with(domain, dlen, "facebook.com", 12) ||
            dom_ends_with(domain, dlen, "instagram.com", 13) ||
            dom_ends_with(domain, dlen, "tiktok.com", 10) ||
            dom_ends_with(domain, dlen, "pinterest.com", 13)) return -0.22;
        return 0.0;
    }
    if (last == 'v' && dlen >= 4 && ascii_strncasecmp(domain + dlen - 4, ".gov", 4) == 0) return 0.14;
    if (last == 'u' && dlen >= 4 && ascii_strncasecmp(domain + dlen - 4, ".edu", 4) == 0) return 0.14;
    if (last == 'd' && dlen >= 6 && (ascii_strncasecmp(domain + dlen - 6, ".go.id", 6) == 0 ||
                                     ascii_strncasecmp(domain + dlen - 6, ".ac.id", 6) == 0)) return 0.14;
    if (last == 'o' && dom_ends_with(domain, dlen, "modelcontextprotocol.io", 23)) return 0.14;
    if (last == 'e' && dom_ends_with(domain, dlen, "research.google", 15)) return 0.14;
    if (dlen >= 10 && contains_ci(domain, dlen, "pinterest.", 10)) return -0.22;
    return 0.0;
}

static inline double doc_jaccard_sig(const CandDoc *a, const CandDoc *b) {
    if (a->sig_count == 0 || b->sig_count == 0) return 0.0;
    uint64_t common = a->sig_bloom & b->sig_bloom;
    if (common == 0ULL) return 0.0;
    int inter = 0;
    for (int i = 0; i < a->sig_count; i++) {
        uint64_t h = a->sig_hashes[i];
        if (!(common & (1ULL << (h & 63u)))) continue;
        for (int j = 0; j < b->sig_count; j++) {
            if (h == b->sig_hashes[j]) { inter++; break; }
        }
    }
    int uni = a->sig_count + b->sig_count - inter;
    return uni > 0 ? (double)inter / (double)uni : 0.0;
}

/* ---------- Python Binding: tokenize(text) ---------- */
static PyObject *py_tokenize(PyObject *self, PyObject *args) {
    (void)self;
    const char *text = NULL;
    Py_ssize_t len = 0;
    int keep_stop = 0;
    if (!PyArg_ParseTuple(args, "s#|i", &text, &len, &keep_stop)) return NULL;

    TokenVec tv;
    tv_init(&tv);
    Py_BEGIN_ALLOW_THREADS
    tokenize_into(text, (size_t)len, &tv, 4096, keep_stop);
    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New((Py_ssize_t)tv.count);
    if (!out) { tv_free(&tv); return NULL; }
    for (size_t i = 0; i < tv.count; i++) {
        PyObject *s = PyUnicode_FromStringAndSize(tv.items[i].text, tv.items[i].len);
        if (!s) { Py_DECREF(out); tv_free(&tv); return NULL; }
        PyList_SetItem(out, (Py_ssize_t)i, s);
    }
    tv_free(&tv);
    return out;
}

/* ---------- Python Binding: extract_html(html, max_chars=20000) ---------- */
static PyObject *py_extract_html(PyObject *self, PyObject *args) {
    (void)self;
    const char *html = NULL;
    Py_ssize_t html_len = 0;
    long max_chars = 20000;
    if (!PyArg_ParseTuple(args, "s#|l", &html, &html_len, &max_chars)) return NULL;
    if (max_chars < 200) max_chars = 200;
    if (max_chars > 120000) max_chars = 120000;

    HtmlExtractResult res;
    Py_BEGIN_ALLOW_THREADS
    c_extract_html(html, (size_t)html_len, (size_t)max_chars, &res);
    Py_END_ALLOW_THREADS

    PyObject *dict = PyDict_New();
    if (!dict) {
        sb_free(&res.title); sb_free(&res.meta_desc); sb_free(&res.author);
        sb_free(&res.og_image); sb_free(&res.markdown); sb_free(&res.plain);
        sb_free(&res.headings_joined); sb_free(&res.links_joined);
        return NULL;
    }

    PyObject *o_title = PyUnicode_FromStringAndSize(res.title.data, (Py_ssize_t)res.title.len);
    PyObject *o_desc = PyUnicode_FromStringAndSize(res.meta_desc.data, (Py_ssize_t)res.meta_desc.len);
    PyObject *o_author = PyUnicode_FromStringAndSize(res.author.data, (Py_ssize_t)res.author.len);
    PyObject *o_ogimg = PyUnicode_FromStringAndSize(res.og_image.data, (Py_ssize_t)res.og_image.len);
    PyObject *o_md = PyUnicode_FromStringAndSize(res.markdown.data, (Py_ssize_t)res.markdown.len);
    PyObject *o_plain = PyUnicode_FromStringAndSize(res.plain.data, (Py_ssize_t)res.plain.len);
    PyObject *o_words = PyLong_FromLong(res.word_count);
    PyObject *o_chars = PyLong_FromLong((long)res.markdown.len);
    double sig = html_len > 0 ? (double)res.plain.len / (double)html_len : 0.0;
    if (sig > 1.0) sig = 1.0;
    PyObject *o_sig = PyFloat_FromDouble(sig);

    PyObject *o_heads = PyList_New(0);
    if (o_heads && res.headings_joined.len > 0) {
        size_t pos = 0;
        while (pos < res.headings_joined.len) {
            size_t nl = pos;
            while (nl < res.headings_joined.len && res.headings_joined.data[nl] != '\n') nl++;
            PyObject *h = PyUnicode_FromStringAndSize(res.headings_joined.data + pos, (Py_ssize_t)(nl - pos));
            if (h) { PyList_Append(o_heads, h); Py_DECREF(h); }
            pos = nl + 1;
        }
    }

    PyObject *o_links = PyList_New(0);
    if (o_links && res.links_joined.len > 0) {
        size_t pos = 0;
        while (pos < res.links_joined.len) {
            size_t nl = pos;
            while (nl < res.links_joined.len && res.links_joined.data[nl] != '\n') nl++;
            size_t tab = pos;
            while (tab < nl && res.links_joined.data[tab] != '\t') tab++;
            size_t href_len = tab - pos;
            size_t txt_start = (tab < nl) ? tab + 1 : nl;
            size_t txt_end = nl;
            while (txt_start < txt_end && res.links_joined.data[txt_start] == ' ') txt_start++;
            while (txt_end > txt_start && res.links_joined.data[txt_end - 1] == ' ') txt_end--;
            if (href_len > 0) {
                PyObject *lrow = PyDict_New();
                if (lrow) {
                    PyObject *ohref = PyUnicode_FromStringAndSize(res.links_joined.data + pos, (Py_ssize_t)href_len);
                    PyObject *otxt = PyUnicode_FromStringAndSize(res.links_joined.data + txt_start, (Py_ssize_t)(txt_end - txt_start));
                    if (ohref) { PyDict_SetItemString(lrow, "href", ohref); Py_DECREF(ohref); }
                    if (otxt) { PyDict_SetItemString(lrow, "text", otxt); Py_DECREF(otxt); }
                    PyList_Append(o_links, lrow);
                    Py_DECREF(lrow);
                }
            }
            pos = nl + 1;
        }
    }

    PyDict_SetItemString(dict, "title", o_title); Py_XDECREF(o_title);
    PyDict_SetItemString(dict, "excerpt", o_desc); Py_XDECREF(o_desc);
    PyDict_SetItemString(dict, "author", o_author); Py_XDECREF(o_author);
    PyDict_SetItemString(dict, "og_image", o_ogimg); Py_XDECREF(o_ogimg);
    PyDict_SetItemString(dict, "markdown", o_md); Py_XDECREF(o_md);
    PyDict_SetItemString(dict, "text", o_plain); Py_XDECREF(o_plain);
    PyDict_SetItemString(dict, "headings", o_heads); Py_XDECREF(o_heads);
    PyDict_SetItemString(dict, "links", o_links); Py_XDECREF(o_links);
    PyDict_SetItemString(dict, "word_count", o_words); Py_XDECREF(o_words);
    PyDict_SetItemString(dict, "char_count", o_chars); Py_XDECREF(o_chars);
    PyDict_SetItemString(dict, "signal_ratio", o_sig); Py_XDECREF(o_sig);

    sb_free(&res.title);
    sb_free(&res.meta_desc);
    sb_free(&res.author);
    sb_free(&res.og_image);
    sb_free(&res.markdown);
    sb_free(&res.plain);
    sb_free(&res.headings_joined);
    sb_free(&res.links_joined);
    return dict;
}

/* ---------- Zero-copy PyDict UTF-8 string borrow (pre-interned key fast path) ---------- */
static inline const char *borrow_dict_str_k(PyObject *dict, PyObject *key, size_t *out_len) {
    PyObject *val = PyDict_GetItem(dict, key);
    if (!val || !PyUnicode_Check(val)) {
        *out_len = 0;
        return "";
    }
    Py_ssize_t slen = 0;
    const char *s = PyUnicode_AsUTF8AndSize(val, &slen);
    if (!s) {
        PyErr_Clear();
        *out_len = 0;
        return "";
    }
    *out_len = (size_t)slen;
    return s;
}

static inline double get_dict_double_k(PyObject *dict, PyObject *key, double fallback) {
    PyObject *val = PyDict_GetItem(dict, key);
    if (!val) return fallback;
    double d = PyFloat_AsDouble(val);
    if (PyErr_Occurred()) { PyErr_Clear(); return fallback; }
    return d;
}


/* ---------- Tiny L1-Resident 64-Slot Query Term Hash Map (O(1) Lookup) ---------- */
typedef struct {
    uint64_t keys[64];
    int8_t ids[64];
} QHashMap;

static void qhm_init(QHashMap *m, const uint64_t *uniq_q, int n) {
    memset(m->keys, 0, sizeof(m->keys));
    memset(m->ids, -1, sizeof(m->ids));
    for (int i = 0; i < n; i++) {
        uint64_t h = uniq_q[i];
        if (h == 0ULL) h = 1ULL;
        uint32_t slot = (uint32_t)((h ^ (h >> 16)) & 63u);
        while (m->keys[slot] != 0ULL) slot = (slot + 1u) & 63u;
        m->keys[slot] = h;
        m->ids[slot] = (int8_t)i;
    }
}

static inline int qhm_lookup(const QHashMap *m, uint64_t h) {
    if (h == 0ULL) h = 1ULL;
    uint32_t slot = (uint32_t)((h ^ (h >> 16)) & 63u);
    while (m->keys[slot] != 0ULL) {
        if (m->keys[slot] == h) return (int)m->ids[slot];
        slot = (slot + 1u) & 63u;
    }
    return -1;
}

/* ---------- Python Binding: rank_results(query, candidates, max_results=10, mmr_lambda=0.82) ---------- */
static PyObject *py_rank_results(PyObject *self, PyObject *args) {
    (void)self;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    PyObject *cand_list = NULL;
    int max_results = 10;
    double mmr_lambda = 0.82;
    if (!PyArg_ParseTuple(args, "s#O|id", &query, &qlen, &cand_list, &max_results, &mmr_lambda)) {
        return NULL;
    }
    if (!PyList_Check(cand_list)) {
        PyErr_SetString(PyExc_TypeError, "candidates must be a list of dicts");
        return NULL;
    }

    Py_ssize_t n_docs = PyList_Size(cand_list);
    if (n_docs == 0) return PyList_New(0);
    if (max_results < 1) max_results = 1;
    if (max_results > (int)n_docs) max_results = (int)n_docs;

    CandDoc *docs = (CandDoc *)calloc((size_t)n_docs, sizeof(CandDoc));
    if (!docs) return PyErr_NoMemory();

    /* Zero-copy borrow via pre-interned PyUnicode keys (zero temp string allocations) */
    for (Py_ssize_t i = 0; i < n_docs; i++) {
        PyObject *item = PyList_GetItem(cand_list, i);
        docs[i].orig_index = (int)i;
        if (PyDict_Check(item)) {
            docs[i].title = borrow_dict_str_k(item, g_keys.title, &docs[i].title_len);
            docs[i].url = borrow_dict_str_k(item, g_keys.url, &docs[i].url_len);
            docs[i].domain = borrow_dict_str_k(item, g_keys.domain, &docs[i].domain_len);
            docs[i].snippet = borrow_dict_str_k(item, g_keys.snippet, &docs[i].snippet_len);
            docs[i].content = borrow_dict_str_k(item, g_keys.content, &docs[i].content_len);
            docs[i].rrf_score = get_dict_double_k(item, g_keys.rrf_score, 0.04);
            docs[i].source_count = (int)get_dict_double_k(item, g_keys.source_count, 1.0);
            docs[i].authority = get_dict_double_k(item, g_keys.authority, 0.0);
            docs[i].recency = get_dict_double_k(item, g_keys.recency, 0.0);
        }
    }

    int *selected_order = (int *)malloc((size_t)max_results * sizeof(int));
    int selected_n = 0;
    HashArena arena;
    if (!ha_init(&arena, (size_t)n_docs * 220 + 128)) {
        free(selected_order);
        free(docs);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    size_t q_off = arena.count;
    size_t q_cnt = tokenize_hashes_into(query, (size_t)qlen, &arena, 32, 0);
    if (q_cnt == 0) {
        q_cnt = tokenize_hashes_into(query, (size_t)qlen, &arena, 32, 1);
    }

    uint64_t uniq_q[32] = {0};
    int uniq_q_n = 0;
    for (size_t i = 0; i < q_cnt && uniq_q_n < 32; i++) {
        uint64_t h = arena.hashes[q_off + i];
        int dup = 0;
        for (int j = 0; j < uniq_q_n; j++) {
            if (uniq_q[j] == h) { dup = 1; break; }
        }
        if (!dup) uniq_q[uniq_q_n++] = h;
    }

    QHashMap qmap;
    qhm_init(&qmap, uniq_q, uniq_q_n);

    uint64_t q_bigrams[32] = {0};
    int q_bigram_n = 0;
    for (size_t i = 0; i + 1 < q_cnt && q_bigram_n < 32; i++) {
        q_bigrams[q_bigram_n++] = bigram_hash(arena.hashes[q_off + i], arena.hashes[q_off + i + 1]);
    }
    QHashMap bgmap;
    qhm_init(&bgmap, q_bigrams, q_bigram_n);

    TrigramSet q_tg;
    tg_build(&q_tg, query, (size_t)qlen);

    uint64_t q_phonetics[24];
    size_t q_phonetic_n = collect_phonetic_hashes(query, (size_t)qlen, q_phonetics, 24);
    uint64_t q_xling[24];
    size_t q_xling_n = collect_xling_query_hashes(query, (size_t)qlen, q_xling, 24);
    QHashMap xlmap;
    if (q_xling_n > 0) qhm_init(&xlmap, q_xling, (int)q_xling_n);

    double total_wlen = 0.0;
    int df[32] = {0};

    /* Single pass: tokenize, accumulate weighted TF + DF + title hits + domain hash */
    for (Py_ssize_t i = 0; i < n_docs; i++) {
        CandDoc *d = &docs[i];
        d->domain_hash = d->domain_len > 0 ? fnv1a_64(d->domain, d->domain_len) : 0ULL;

        d->t_off = arena.count;
        d->t_len = tokenize_hashes_into(d->title, d->title_len, &arena, 36, 0);
        d->u_off = arena.count;
        d->u_len = tokenize_hashes_into(d->url, d->url_len, &arena, 28, 0);
        d->s_off = arena.count;
        d->s_len = tokenize_hashes_into(d->snippet, d->snippet_len, &arena, 72, 0);
        d->c_off = arena.count;
        d->c_len = 0;
        if (d->content_len > 0) {
            size_t cl = d->content_len > 4000 ? 4000 : d->content_len;
            d->c_len = tokenize_hashes_into(d->content, cl, &arena, 80, 0);
        }

        double wlen = d->t_len * 3.0 + d->u_len * 1.5 + d->s_len * 1.2 + d->c_len * 0.6;
        total_wlen += (wlen > 1.0 ? wlen : 1.0);

        d->sig_count = 0;
        uint64_t sb = 0ULL;
        for (size_t k = 0; k < d->t_len && d->sig_count < 10; k++) {
            uint64_t h = arena.hashes[d->t_off + k];
            d->sig_hashes[d->sig_count++] = h;
            sb |= (1ULL << (h & 63u));
        }
        for (size_t k = 0; k < d->s_len && d->sig_count < 16; k++) {
            uint64_t h = arena.hashes[d->s_off + k];
            d->sig_hashes[d->sig_count++] = h;
            sb |= (1ULL << (h & 63u));
        }
        d->sig_bloom = sb;

        const uint64_t *th = arena.hashes + d->t_off;
        const uint64_t *uh = arena.hashes + d->u_off;
        const uint64_t *sh = arena.hashes + d->s_off;
        const uint64_t *ch = arena.hashes + d->c_off;
        uint32_t mm = 0u, tm = 0u;
        for (size_t k = 0; k < d->t_len; k++) {
            int qid = qhm_lookup(&qmap, th[k]);
            if (qid >= 0) { d->w_tf[qid] += 3.4f; mm |= (1u << qid); tm |= (1u << qid); }
        }
        for (size_t k = 0; k < d->u_len; k++) {
            int qid = qhm_lookup(&qmap, uh[k]);
            if (qid >= 0) { d->w_tf[qid] += 1.9f; mm |= (1u << qid); }
        }
        for (size_t k = 0; k < d->s_len; k++) {
            int qid = qhm_lookup(&qmap, sh[k]);
            if (qid >= 0) { d->w_tf[qid] += 1.3f; mm |= (1u << qid); }
        }
        for (size_t k = 0; k < d->c_len; k++) {
            int qid = qhm_lookup(&qmap, ch[k]);
            if (qid >= 0) { d->w_tf[qid] += 0.9f; mm |= (1u << qid); }
        }
        d->match_mask = mm;
        d->title_mask = tm;
        while (mm) {
            int q = __builtin_ctz(mm);
            df[q]++;
            mm &= mm - 1u;
        }
    }

    double avgdl = total_wlen / (double)n_docs;
    if (avgdl < 12.0) avgdl = 12.0;

    double idf_cache[32];
    for (int q = 0; q < uniq_q_n; q++) {
        idf_cache[q] = log(1.0 + ((double)n_docs - (double)df[q] + 0.5) / ((double)df[q] + 0.5));
    }

    double max_bm25 = 0.0001;
    for (Py_ssize_t i = 0; i < n_docs; i++) {
        CandDoc *d = &docs[i];
        double wlen = d->t_len * 3.0 + d->u_len * 1.5 + d->s_len * 1.2 + d->c_len * 0.6;
        if (wlen < 1.0) wlen = 1.0;

        const uint64_t *th = arena.hashes + d->t_off;
        const uint64_t *uh = arena.hashes + d->u_off;
        const uint64_t *sh = arena.hashes + d->s_off;

        double bm25 = 0.0;
        const double k1 = 1.4;
        const double b = 0.65;
        double denom_norm = k1 * (1.0 - b + b * (wlen / avgdl));
        int matched_q = __builtin_popcount(d->match_mask);
        int title_matched_q = __builtin_popcount(d->title_mask);

        uint32_t mm = d->match_mask;
        while (mm) {
            int q = __builtin_ctz(mm);
            double tf = (double)d->w_tf[q];
            bm25 += idf_cache[q] * ((tf * (k1 + 1.0)) / (tf + denom_norm));
            mm &= mm - 1u;
        }

        /* O(tokens) single-pass bigram check via L1-resident bgmap */
        double bigram_hits = 0.0;
        if (q_bigram_n > 0 && matched_q >= 2) {
            uint32_t bg_seen = 0u;
            for (size_t k = 0; k + 1 < d->t_len; k++) {
                int gid = qhm_lookup(&bgmap, bigram_hash(th[k], th[k + 1]));
                if (gid >= 0 && !(bg_seen & (1u << gid))) { bg_seen |= (1u << gid); bigram_hits += 1.5; }
            }
            for (size_t k = 0; k + 1 < d->s_len; k++) {
                int gid = qhm_lookup(&bgmap, bigram_hash(sh[k], sh[k + 1]));
                if (gid >= 0 && !(bg_seen & (1u << gid))) { bg_seen |= (1u << gid); bigram_hits += 0.9; }
            }
            for (size_t k = 0; k + 1 < d->u_len; k++) {
                int gid = qhm_lookup(&bgmap, bigram_hash(uh[k], uh[k + 1]));
                if (gid >= 0 && !(bg_seen & (1u << gid))) { bg_seen |= (1u << gid); bigram_hits += 0.8; }
            }
        }
        double phrase_bonus = 0.0;
        if (q_bigram_n > 0) {
            phrase_bonus += 0.28 * (bigram_hits / (double)q_bigram_n);
            if (phrase_bonus > 0.38) phrase_bonus = 0.38;
        }
        if (qlen >= 5 && matched_q >= 2) {
            if (contains_ci(d->title, d->title_len, query, (size_t)qlen)) phrase_bonus += 0.25;
            else if (contains_ci(d->snippet, d->snippet_len, query, (size_t)qlen)) phrase_bonus += 0.14;
        }

        double cov = uniq_q_n > 0 ? (double)matched_q / (double)uniq_q_n : 0.5;
        double fuzzy = 0.0;
        double phonetic = 0.0;
        double xling = 0.0;
        if (cov < 0.99) {
            double f_title = tg_recall(&q_tg, d->title, d->title_len);
            double f_snip = tg_recall(&q_tg, d->snippet, d->snippet_len);
            fuzzy = f_title > f_snip ? f_title : (f_title * 0.6 + f_snip * 0.45);
            if (fuzzy > 1.0) fuzzy = 1.0;

            if (q_phonetic_n > 0) {
                uint64_t doc_ph[48];
                size_t dp_n = collect_phonetic_hashes(d->title, d->title_len, doc_ph, 24);
                size_t snip_lim = d->snippet_len > 280 ? 280 : d->snippet_len;
                size_t dp_s = collect_phonetic_hashes(d->snippet, snip_lim, doc_ph + dp_n, 48 - dp_n);
                dp_n += dp_s;
                size_t ph_hits = 0;
                for (size_t qi = 0; qi < q_phonetic_n; qi++) {
                    for (size_t di = 0; di < dp_n; di++) {
                        if (q_phonetics[qi] == doc_ph[di]) { ph_hits++; break; }
                    }
                }
                phonetic = (double)ph_hits / (double)q_phonetic_n;
                if (phonetic > fuzzy) fuzzy = fuzzy * 0.45 + phonetic * 0.55;
            }
        }
        if (q_xling_n > 0) {
            uint32_t xl_mask = 0u;
            for (size_t k = 0; k < d->t_len; k++) { int x = qhm_lookup(&xlmap, th[k]); if (x >= 0) xl_mask |= (1u << x); }
            for (size_t k = 0; k < d->s_len; k++) { int x = qhm_lookup(&xlmap, sh[k]); if (x >= 0) xl_mask |= (1u << x); }
            for (size_t k = 0; k < d->u_len; k++) { int x = qhm_lookup(&xlmap, uh[k]); if (x >= 0) xl_mask |= (1u << x); }
            xling = (double)__builtin_popcount(xl_mask) / (double)q_xling_n;
        }

        d->bm25_score = bm25;
        d->phrase_score = phrase_bonus;
        d->fuzzy_score = fuzzy;
        d->phonetic_score = phonetic;
        d->xling_score = xling;
        d->coverage = cov;
        double title_cov = uniq_q_n > 0 ? (double)title_matched_q / (double)uniq_q_n : 0.3;
        if (bm25 > max_bm25) max_bm25 = bm25;

        int has_match = (matched_q > 0) || (fuzzy >= 0.45) || (phonetic >= 0.55) || (xling >= 0.50);
        double auth_prior = has_match ? (domain_prior(d->domain, d->domain_len) + d->authority) : 0.0;
        double consensus = (has_match && d->source_count > 1) ? ((d->source_count - 1) * 0.16) : 0.0;
        double snip_qual = has_match ? (d->snippet_len >= 90 ? 0.09 : (double)d->snippet_len / 1100.0) : 0.0;
        double fuzzy_bonus = (fuzzy >= 0.35) ? (fuzzy * 0.34) : 0.0;
        double phonetic_bonus = (phonetic >= 0.45) ? (phonetic * 0.16) : 0.0;
        double xling_bonus = (xling > 0.0) ? (xling * 0.22) : 0.0;

        d->final_score = d->rrf_score * 5.0 + d->coverage * 0.52 + title_cov * 0.34 +
                         phrase_bonus * 1.12 + fuzzy_bonus + phonetic_bonus + xling_bonus +
                         consensus + auth_prior + d->recency * 0.07 + snip_qual;
    }

    for (Py_ssize_t i = 0; i < n_docs; i++) {
        if (docs[i].authority <= -0.9) {
            docs[i].final_score = 0.01;
        } else if (docs[i].coverage <= 0.0001 && docs[i].fuzzy_score < 0.45 &&
                   docs[i].phonetic_score < 0.55 && docs[i].xling_score < 0.50) {
            double low = docs[i].rrf_score * 1.4;
            if (low > 0.12) low = 0.12;
            if (low < 0.03) low = 0.03;
            docs[i].final_score = low;
        } else {
            double bm25_norm = docs[i].bm25_score / max_bm25;
            double raw = docs[i].final_score + bm25_norm * 0.54;
            if (raw < 0.0) raw = 0.0;
            double scaled = 1.0 - exp(-0.98 * raw);
            if (scaled > 0.995) scaled = 0.995;
            if (scaled < 0.14) scaled = 0.14;
            docs[i].final_score = scaled;
        }
    }

    /* Incremental O(K * N) MMR selection (eliminates O(K^2 * N) redundant pair comparisons) */
    for (int step = 0; step < max_results; step++) {
        int best_idx = -1;
        double best_mmr = -1e9;
        for (Py_ssize_t i = 0; i < n_docs; i++) {
            if (docs[i].selected) continue;
            int sd = docs[i].mmr_same_dom;
            double dom_penalty = (sd >= 2) ? 0.35 : (sd == 1 ? 0.08 : 0.0);
            double mmr = mmr_lambda * docs[i].final_score - (1.0 - mmr_lambda) * docs[i].mmr_max_sim - dom_penalty;
            if (mmr > best_mmr) {
                best_mmr = mmr;
                best_idx = (int)i;
            }
        }
        if (best_idx < 0) break;
        docs[best_idx].selected = 1;
        selected_order[selected_n++] = best_idx;

        if (step + 1 < max_results) {
            const CandDoc *picked = &docs[best_idx];
            for (Py_ssize_t i = 0; i < n_docs; i++) {
                if (docs[i].selected) continue;
                double sim = doc_jaccard_sig(&docs[i], picked);
                if (sim > docs[i].mmr_max_sim) docs[i].mmr_max_sim = sim;
                if (picked->domain_len > 0 && docs[i].domain_hash == picked->domain_hash &&
                    docs[i].domain_len == picked->domain_len &&
                    memcmp(docs[i].domain, picked->domain, picked->domain_len) == 0) {
                    docs[i].mmr_same_dom++;
                }
            }
        }
    }

    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New((Py_ssize_t)selected_n);
    if (out) {
        for (int s = 0; s < selected_n; s++) {
            CandDoc *d = &docs[selected_order[s]];
            PyObject *row = PyDict_New();
            PyObject *o_idx = PyLong_FromLong(d->orig_index);
            PyObject *o_sc = PyFloat_FromDouble(floor(d->final_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_bm = PyFloat_FromDouble(floor(d->bm25_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_ph = PyFloat_FromDouble(floor(d->phrase_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_fz = PyFloat_FromDouble(floor(d->fuzzy_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_pn = PyFloat_FromDouble(floor(d->phonetic_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_xl = PyFloat_FromDouble(floor(d->xling_score * 1000.0 + 0.5) / 1000.0);
            PyObject *o_cv = PyFloat_FromDouble(floor(d->coverage * 1000.0 + 0.5) / 1000.0);
            PyDict_SetItem(row, g_keys.index, o_idx); Py_XDECREF(o_idx);
            PyDict_SetItem(row, g_keys.score, o_sc); Py_XDECREF(o_sc);
            PyDict_SetItem(row, g_keys.bm25, o_bm); Py_XDECREF(o_bm);
            PyDict_SetItem(row, g_keys.phrase, o_ph); Py_XDECREF(o_ph);
            PyDict_SetItem(row, g_keys.fuzzy, o_fz); Py_XDECREF(o_fz);
            PyDict_SetItem(row, g_keys.phonetic, o_pn); Py_XDECREF(o_pn);
            PyDict_SetItem(row, g_keys.cross_lingual, o_xl); Py_XDECREF(o_xl);
            PyDict_SetItem(row, g_keys.coverage, o_cv); Py_XDECREF(o_cv);
            PyList_SetItem(out, (Py_ssize_t)s, row);
        }
    }

    ha_free(&arena);
    free(selected_order);
    free(docs);
    return out;
}

static int count_hash_hits(const TokenVec *tv, uint64_t h) {
    int c = 0;
    for (size_t i = 0; i < tv->count; i++) {
        if (tv->items[i].hash == h) c++;
    }
    return c;
}

/* ---------- Python Binding: extractive_answer(query, texts, max_sentences=3) ---------- */
typedef struct {
    char *text;
    size_t len;
    int ref_idx;
    double score;
    uint64_t prefix_hash;
} SentCand;

static PyObject *py_extractive_answer(PyObject *self, PyObject *args) {
    (void)self;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    PyObject *texts_list = NULL;
    int max_sentences = 3;
    if (!PyArg_ParseTuple(args, "s#O|i", &query, &qlen, &texts_list, &max_sentences)) return NULL;
    if (!PyList_Check(texts_list)) {
        PyErr_SetString(PyExc_TypeError, "texts must be a list of strings");
        return NULL;
    }

    Py_ssize_t n_texts = PyList_Size(texts_list);
    if (n_texts == 0) return PyUnicode_FromString("");
    if (max_sentences < 1) max_sentences = 1;
    if (max_sentences > 6) max_sentences = 6;

    char **inputs = (char **)calloc((size_t)n_texts, sizeof(char *));
    size_t *in_lens = (size_t *)calloc((size_t)n_texts, sizeof(size_t));
    for (Py_ssize_t i = 0; i < n_texts; i++) {
        PyObject *o = PyList_GetItem(texts_list, i);
        if (o && PyUnicode_Check(o)) {
            Py_ssize_t sl = 0;
            const char *s = PyUnicode_AsUTF8AndSize(o, &sl);
            if (s && sl > 0) {
                size_t cap = (size_t)sl > 3000 ? 3000 : (size_t)sl;
                inputs[i] = (char *)malloc(cap + 1);
                if (inputs[i]) {
                    memcpy(inputs[i], s, cap);
                    inputs[i][cap] = '\0';
                    in_lens[i] = cap;
                }
            }
        }
    }

    StrBuf answer;
    sb_init(&answer, 1024);

    Py_BEGIN_ALLOW_THREADS
    TokenVec qtoks;
    tv_init(&qtoks);
    tokenize_into(query, (size_t)qlen, &qtoks, 24, 0);

    SentCand cands[160];
    int cand_n = 0;

    for (Py_ssize_t t = 0; t < n_texts && cand_n < 160; t++) {
        if (!inputs[t] || in_lens[t] == 0) continue;
        const char *s = inputs[t];
        size_t slen = in_lens[t];
        size_t pos = 0;
        while (pos < slen && cand_n < 160) {
            while (pos < slen && (isspace((unsigned char)s[pos]) || s[pos] == '#' || s[pos] == '-' || s[pos] == '*')) pos++;
            size_t start = pos;
            while (pos < slen) {
                if ((s[pos] == '.' || s[pos] == '!' || s[pos] == '?') &&
                    (pos + 1 >= slen || isspace((unsigned char)s[pos + 1]))) {
                    pos++;
                    break;
                }
                if (s[pos] == '\n' && pos + 1 < slen && s[pos + 1] == '\n') {
                    break;
                }
                pos++;
            }
            size_t raw_len = pos - start;
            if (raw_len >= 42 && raw_len <= 320 && !contains_ci(s + start, raw_len, "```", 3)) {
                /* Collapse whitespace */
                char *clean = (char *)malloc(raw_len + 1);
                size_t clen = 0;
                for (size_t k = 0; k < raw_len; k++) {
                    char ch = s[start + k];
                    if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                    if (ch == ' ' && (clen == 0 || clean[clen - 1] == ' ')) continue;
                    clean[clen++] = ch;
                }
                while (clen > 0 && clean[clen - 1] == ' ') clen--;
                clean[clen] = '\0';

                if (clen >= 40) {
                    TokenVec stoks;
                    tv_init(&stoks);
                    tokenize_into(clean, clen, &stoks, 80, 0);
                    int hits = 0;
                    for (size_t q = 0; q < qtoks.count; q++) {
                        if (count_hash_hits(&stoks, qtoks.items[q].hash) > 0) hits++;
                    }
                    tv_free(&stoks);
                    if (hits > 0 && qtoks.count > 0) {
                        double sc = ((double)hits / (double)qtoks.count) * 2.2 - (double)t * 0.12;
                        if (qlen >= 5 && contains_ci(clean, clen, query, (size_t)qlen)) sc += 0.5;
                        cands[cand_n].text = clean;
                        cands[cand_n].len = clen;
                        cands[cand_n].ref_idx = (int)t + 1;
                        cands[cand_n].score = sc;
                        cands[cand_n].prefix_hash = fnv1a_64(clean, clen < 36 ? clen : 36);
                        cand_n++;
                        continue;
                    }
                }
                free(clean);
            }
        }
    }

    /* Greedy select top sentences with prefix deduplication */
    int used[160] = {0};
    int picked = 0;
    for (int step = 0; step < max_sentences && step < cand_n; step++) {
        int best = -1;
        double best_sc = -1e9;
        for (int i = 0; i < cand_n; i++) {
            if (used[i]) continue;
            if (cands[i].score > best_sc) { best_sc = cands[i].score; best = i; }
        }
        if (best < 0) break;
        used[best] = 1;
        int dup = 0;
        for (int j = 0; j < cand_n; j++) {
            if (j != best && used[j] == 2 && cands[j].prefix_hash == cands[best].prefix_hash) {
                dup = 1; break;
            }
        }
        if (dup) continue;
        used[best] = 2;
        if (picked > 0) sb_putc(&answer, ' ');
        sb_puts(&answer, cands[best].text, cands[best].len);
        char refbuf[16];
        int rlen = snprintf(refbuf, sizeof(refbuf), " [%d]", cands[best].ref_idx);
        if (rlen > 0) sb_puts(&answer, refbuf, (size_t)rlen);
        picked++;
    }

    for (int i = 0; i < cand_n; i++) free(cands[i].text);
    tv_free(&qtoks);
    Py_END_ALLOW_THREADS

    for (Py_ssize_t i = 0; i < n_texts; i++) free(inputs[i]);
    free(inputs);
    free(in_lens);

    PyObject *out = PyUnicode_FromStringAndSize(answer.data, (Py_ssize_t)answer.len);
    sb_free(&answer);
    return out;
}

/* ---------- Python Binding: chunk_and_rank_docs(markdown, query, max_tokens=3500, max_chunks=10) ---------- */
typedef struct {
    char *heading;
    size_t heading_len;
    char *content;
    size_t content_len;
    int code_blocks;
    int est_tokens;
    double score;
} DocChunk;

static PyObject *py_chunk_and_rank_docs(PyObject *self, PyObject *args) {
    (void)self;
    const char *md = NULL;
    Py_ssize_t md_len = 0;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    int max_tokens = 3500;
    int max_chunks = 10;
    if (!PyArg_ParseTuple(args, "s#s#|ii", &md, &md_len, &query, &qlen, &max_tokens, &max_chunks)) {
        return NULL;
    }
    if (max_tokens < 300) max_tokens = 300;
    if (max_chunks < 1) max_chunks = 1;
    if (max_chunks > 24) max_chunks = 24;

    DocChunk *chunks = NULL;
    size_t chunk_n = 0, chunk_cap = 0;
    int *picked_idx = NULL;
    int picked_n = 0;

    Py_BEGIN_ALLOW_THREADS
    TokenVec qtoks;
    tv_init(&qtoks);
    tokenize_into(query, (size_t)qlen, &qtoks, 24, 0);

    StrBuf cur_head, cur_body;
    sb_init(&cur_head, 128);
    sb_put_cstr(&cur_head, "Overview");
    sb_init(&cur_body, 1024);

    int in_fence = 0;
    int fence_count = 0;
    size_t pos = 0;

    while (pos <= (size_t)md_len) {
        size_t line_start = pos;
        while (pos < (size_t)md_len && md[pos] != '\n') pos++;
        size_t line_len = pos - line_start;
        int at_eof = (pos >= (size_t)md_len);
        if (!at_eof) pos++;

        const char *line = md + line_start;
        size_t ltrim = 0;
        while (ltrim < line_len && (line[ltrim] == ' ' || line[ltrim] == '\t')) ltrim++;

        int is_fence_line = (line_len - ltrim >= 3 && memcmp(line + ltrim, "```", 3) == 0);
        int is_heading_line = 0;
        size_t h_skip = 0;
        if (!in_fence && line_len >= 2 && line[0] == '#') {
            size_t hc = 0;
            while (hc < line_len && hc < 3 && line[hc] == '#') hc++;
            if (hc >= 1 && hc <= 3 && hc < line_len && line[hc] == ' ') {
                is_heading_line = 1;
                h_skip = hc + 1;
            }
        }

        int should_flush = at_eof || is_heading_line || (!in_fence && cur_body.len > 2400);
        if (should_flush && cur_body.len >= 55) {
            if (chunk_n >= chunk_cap) {
                chunk_cap = chunk_cap == 0 ? 32 : chunk_cap * 2;
                chunks = (DocChunk *)realloc(chunks, chunk_cap * sizeof(DocChunk));
            }
            DocChunk *c = &chunks[chunk_n++];
            c->heading = (char *)malloc(cur_head.len + 1);
            memcpy(c->heading, cur_head.data, cur_head.len + 1);
            c->heading_len = cur_head.len;
            c->content = (char *)malloc(cur_body.len + 1);
            memcpy(c->content, cur_body.data, cur_body.len + 1);
            c->content_len = cur_body.len;
            c->code_blocks = fence_count / 2;
            c->est_tokens = (int)((cur_body.len + 3) / 4);
            c->score = 0.0;
            cur_body.len = 0;
            cur_body.data[0] = '\0';
            fence_count = 0;
        }

        if (at_eof) break;

        if (is_heading_line) {
            cur_head.len = 0;
            cur_head.data[0] = '\0';
            sb_puts(&cur_head, line + h_skip, line_len - h_skip);
        }
        if (is_fence_line) {
            in_fence = !in_fence;
            fence_count++;
        }
        sb_puts(&cur_body, line, line_len);
        sb_putc(&cur_body, '\n');
    }

    sb_free(&cur_head);
    sb_free(&cur_body);

    /* Score chunks against query */
    for (size_t i = 0; i < chunk_n; i++) {
        DocChunk *c = &chunks[i];
        TokenVec htoks, btoks;
        tv_init(&htoks);
        tv_init(&btoks);
        tokenize_into(c->heading, c->heading_len, &htoks, 32, 0);
        tokenize_into(c->content, c->content_len, &btoks, 300, 0);

        int hits = 0, h_hits = 0;
        for (size_t q = 0; q < qtoks.count; q++) {
            if (count_hash_hits(&btoks, qtoks.items[q].hash) > 0) hits++;
            if (count_hash_hits(&htoks, qtoks.items[q].hash) > 0) h_hits++;
        }
        double cov = qtoks.count > 0 ? (double)hits / (double)qtoks.count : 0.4;
        double hcov = qtoks.count > 0 ? (double)h_hits / (double)qtoks.count : 0.2;
        double phrase = (qlen >= 4 && contains_ci(c->content, c->content_len, query, (size_t)qlen)) ? 0.35 : 0.0;
        double code_bonus = (c->code_blocks > 3 ? 3 : c->code_blocks) * 0.14;
        double len_pen = c->content_len < 130 ? -0.15 : 0.0;
        double sc = cov * 1.15 + hcov * 0.95 + phrase + code_bonus + len_pen;
        if (sc < 0.05) sc = 0.05;
        c->score = sc;

        tv_free(&htoks);
        tv_free(&btoks);
    }

    /* Greedy pack top chunks within max_tokens */
    picked_idx = (int *)malloc((size_t)max_chunks * sizeof(int));
    int *used = (int *)calloc(chunk_n > 0 ? chunk_n : 1, sizeof(int));
    int used_tokens = 0;

    for (int step = 0; step < (int)chunk_n && picked_n < max_chunks; step++) {
        int best = -1;
        double best_sc = -1e9;
        for (size_t i = 0; i < chunk_n; i++) {
            if (used[i]) continue;
            if (chunks[i].score > best_sc) { best_sc = chunks[i].score; best = (int)i; }
        }
        if (best < 0) break;
        used[best] = 1;
        if (used_tokens + chunks[best].est_tokens > max_tokens && picked_n > 0) continue;
        picked_idx[picked_n++] = best;
        used_tokens += chunks[best].est_tokens;
        if (used_tokens >= max_tokens) break;
    }

    free(used);
    tv_free(&qtoks);
    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New((Py_ssize_t)picked_n);
    if (out) {
        for (int i = 0; i < picked_n; i++) {
            DocChunk *c = &chunks[picked_idx[i]];
            PyObject *d = PyDict_New();
            PyObject *oh = PyUnicode_FromStringAndSize(c->heading, (Py_ssize_t)c->heading_len);
            PyObject *oc = PyUnicode_FromStringAndSize(c->content, (Py_ssize_t)c->content_len);
            PyObject *ob = PyLong_FromLong(c->code_blocks);
            PyObject *ot = PyLong_FromLong(c->est_tokens);
            PyObject *os = PyFloat_FromDouble(floor(c->score * 1000.0 + 0.5) / 1000.0);
            PyDict_SetItemString(d, "heading", oh); Py_XDECREF(oh);
            PyDict_SetItemString(d, "content", oc); Py_XDECREF(oc);
            PyDict_SetItemString(d, "code_blocks", ob); Py_XDECREF(ob);
            PyDict_SetItemString(d, "est_tokens", ot); Py_XDECREF(ot);
            PyDict_SetItemString(d, "relevance_score", os); Py_XDECREF(os);
            PyList_SetItem(out, (Py_ssize_t)i, d);
        }
    }

    free(picked_idx);
    for (size_t i = 0; i < chunk_n; i++) {
        free(chunks[i].heading);
        free(chunks[i].content);
    }
    free(chunks);
    return out;
}

/* ---------- Python Binding: extract_keywords(title, body, top_k=8) ---------- */
typedef struct {
    uint64_t hash;
    char text[40];
    uint8_t len;
    int weight;
} KwEntry;

static PyObject *py_extract_keywords(PyObject *self, PyObject *args) {
    (void)self;
    const char *title = NULL, *body = NULL;
    Py_ssize_t tlen = 0, blen = 0;
    int top_k = 8;
    if (!PyArg_ParseTuple(args, "s#s#|i", &title, &tlen, &body, &blen, &top_k)) return NULL;
    if (top_k < 1) top_k = 1;
    if (top_k > 24) top_k = 24;

    KwEntry table[512];
    int table_n = 0;

    Py_BEGIN_ALLOW_THREADS
    TokenVec tt, bt;
    tv_init(&tt);
    tv_init(&bt);
    tokenize_into(title, (size_t)tlen, &tt, 64, 0);
    tokenize_into(body, (size_t)(blen > 8000 ? 8000 : blen), &bt, 600, 0);

    for (size_t i = 0; i < tt.count; i++) {
        if (tt.items[i].len < 3) continue;
        int found = -1;
        for (int j = 0; j < table_n; j++) {
            if (table[j].hash == tt.items[i].hash) { found = j; break; }
        }
        if (found >= 0) table[found].weight += 6;
        else if (table_n < 512) {
            table[table_n].hash = tt.items[i].hash;
            memcpy(table[table_n].text, tt.items[i].text, tt.items[i].len + 1);
            table[table_n].len = tt.items[i].len;
            table[table_n].weight = 6;
            table_n++;
        }
    }
    for (size_t i = 0; i < bt.count; i++) {
        if (bt.items[i].len < 3) continue;
        int found = -1;
        for (int j = 0; j < table_n; j++) {
            if (table[j].hash == bt.items[i].hash) { found = j; break; }
        }
        if (found >= 0) table[found].weight += 1;
        else if (table_n < 512) {
            table[table_n].hash = bt.items[i].hash;
            memcpy(table[table_n].text, bt.items[i].text, bt.items[i].len + 1);
            table[table_n].len = bt.items[i].len;
            table[table_n].weight = 1;
            table_n++;
        }
    }
    tv_free(&tt);
    tv_free(&bt);

    /* Partial selection sort for top_k */
    for (int i = 0; i < top_k && i < table_n; i++) {
        int best = i;
        for (int j = i + 1; j < table_n; j++) {
            if (table[j].weight > table[best].weight) best = j;
        }
        if (best != i) {
            KwEntry tmp = table[i];
            table[i] = table[best];
            table[best] = tmp;
        }
    }
    Py_END_ALLOW_THREADS

    int out_n = top_k < table_n ? top_k : table_n;
    PyObject *out = PyList_New((Py_ssize_t)out_n);
    for (int i = 0; i < out_n; i++) {
        PyObject *s = PyUnicode_FromStringAndSize(table[i].text, table[i].len);
        PyList_SetItem(out, (Py_ssize_t)i, s);
    }
    return out;
}

/* ---------- Python Binding: detect_language(text) ---------- */
static const char *ID_MARKERS[] = {
    "apa", "bagaimana", "berapa", "harga", "jual", "beli", "cara", "adalah",
    "dengan", "untuk", "yang", "dari", "dan", "terbaru", "berita", "rokok",
    "kretek", "aksara", "djarum", "indonesia", "jakarta", "surabaya", "bandung",
    "kudus", "resep", "wisata", "toko", "murah", "daftar", "jadwal", "hasil",
    "lirik", "arti", "pengertian", "manfaat", "spesifikasi", "kelebihan",
    "kekurangan", "adalah", "tentang", "dimana", "siapa", "kapan", "kenapa",
    "mengapa", "harganya", "terbaik", "rekomendasi", "alamat", "cabang",
    "shopee", "tokopedia", "blibli", "baca", "jawa", "sunda", "bali", NULL
};

static PyObject *py_detect_language(PyObject *self, PyObject *args) {
    (void)self;
    const char *text = NULL;
    Py_ssize_t len = 0;
    if (!PyArg_ParseTuple(args, "s#", &text, &len)) return NULL;

    int id_hits = 0;
    int total_words = 0;
    int non_ascii = 0;

    Py_BEGIN_ALLOW_THREADS
    char wbuf[40];
    size_t i = 0;
    while (i < (size_t)len) {
        unsigned char c = (unsigned char)text[i];
        if (c >= 0x80) { non_ascii++; i++; continue; }
        if (!isalpha(c)) { i++; continue; }
        size_t wl = 0;
        while (i < (size_t)len && isalpha((unsigned char)text[i])) {
            if (wl < 38) {
                unsigned char ch = (unsigned char)text[i];
                wbuf[wl++] = (ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : (char)ch;
            }
            i++;
        }
        wbuf[wl] = '\0';
        if (wl >= 2) {
            total_words++;
            for (int m = 0; ID_MARKERS[m] != NULL; m++) {
                if (strcmp(wbuf, ID_MARKERS[m]) == 0) {
                    id_hits++;
                    break;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    const char *lang = "en";
    double conf = 0.7;
    int is_id = 0;
    if (id_hits >= 1 && (total_words <= 4 || (double)id_hits / (double)(total_words > 0 ? total_words : 1) >= 0.2)) {
        lang = "id";
        is_id = 1;
        conf = id_hits >= 2 ? 0.95 : 0.82;
    } else if (non_ascii > 3 && non_ascii * 3 >= (int)len) {
        lang = "intl";
        conf = 0.85;
    }

    PyObject *d = PyDict_New();
    PyObject *ol = PyUnicode_FromString(lang);
    PyObject *oc = PyFloat_FromDouble(conf);
    PyObject *oi = PyBool_FromLong(is_id);
    PyDict_SetItemString(d, "lang", ol); Py_DECREF(ol);
    PyDict_SetItemString(d, "confidence", oc); Py_DECREF(oc);
    PyDict_SetItemString(d, "is_regional_id", oi); Py_DECREF(oi);
    return d;
}

/* ---------- Python Binding: rerank_passages(query, docs, window_chars=360) ---------- */
typedef struct {
    char *best_text;
    size_t best_len;
    double best_score;
    double best_cov;
    int scanned;
} PassageResult;

typedef struct {
    uint32_t start;
    uint32_t end;
    int8_t q_id;
    int8_t bg_prev_id; /* bigram formed with token[i-1] -> token[i], or -1 */
} PassageTok;

static PyObject *py_rerank_passages(PyObject *self, PyObject *args) {
    (void)self;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    PyObject *docs_list = NULL;
    int window_chars = 360;
    if (!PyArg_ParseTuple(args, "s#O|i", &query, &qlen, &docs_list, &window_chars)) return NULL;
    if (!PyList_Check(docs_list)) {
        PyErr_SetString(PyExc_TypeError, "docs must be a list of strings");
        return NULL;
    }
    if (window_chars < 140) window_chars = 140;
    if (window_chars > 900) window_chars = 900;

    Py_ssize_t n_docs = PyList_Size(docs_list);
    if (n_docs == 0) return PyList_New(0);

    const char **ptrs = (const char **)calloc((size_t)n_docs, sizeof(const char *));
    size_t *lens = (size_t *)calloc((size_t)n_docs, sizeof(size_t));
    PassageResult *results = (PassageResult *)calloc((size_t)n_docs, sizeof(PassageResult));

    for (Py_ssize_t i = 0; i < n_docs; i++) {
        PyObject *o = PyList_GetItem(docs_list, i);
        if (o && PyUnicode_Check(o)) {
            Py_ssize_t sl = 0;
            const char *s = PyUnicode_AsUTF8AndSize(o, &sl);
            if (s && sl > 0) {
                ptrs[i] = s;
                lens[i] = (size_t)sl;
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    TokenVec qtv;
    tv_init(&qtv);
    tokenize_into(query, (size_t)qlen, &qtv, 24, 0);
    if (qtv.count == 0) tokenize_into(query, (size_t)qlen, &qtv, 24, 1);

    uint64_t q_hashes[24] = {0};
    uint8_t q_first[256] = {0};
    size_t q_cnt = qtv.count > 24 ? 24 : qtv.count;
    for (size_t i = 0; i < q_cnt; i++) {
        q_hashes[i] = qtv.items[i].hash;
        if (qtv.items[i].len > 0) q_first[(unsigned char)qtv.items[i].text[0]] = 1;
    }
    tv_free(&qtv);

    uint64_t uniq_q[24] = {0};
    int uq_n = 0;
    for (size_t i = 0; i < q_cnt && uq_n < 24; i++) {
        int dup = 0;
        for (int j = 0; j < uq_n; j++) if (uniq_q[j] == q_hashes[i]) { dup = 1; break; }
        if (!dup) uniq_q[uq_n++] = q_hashes[i];
    }
    QHashMap qmap;
    qhm_init(&qmap, uniq_q, uq_n);

    int qbg_n = (q_cnt > 1) ? (int)(q_cnt - 1) : 0;
    if (qbg_n > 24) qbg_n = 24;
    /* O(1) 24x24 lookup table: (prev_q_id, cur_q_id) -> bigram index or -1 */
    int8_t bg_lut[24][24];
    memset(bg_lut, -1, sizeof(bg_lut));
    for (int g = 0; g < qbg_n; g++) {
        int a = qhm_lookup(&qmap, q_hashes[g]);
        int b = qhm_lookup(&qmap, q_hashes[g + 1]);
        if (a >= 0 && b >= 0 && bg_lut[a][b] < 0) bg_lut[a][b] = (int8_t)g;
    }

    TrigramSet q_tg;
    tg_build(&q_tg, query, (size_t)qlen);

    typedef struct {
        size_t ws;
        size_t we;
        double lex_base;
        double cov;
        int hits;
    } WinCand;

    PassageTok *toks = NULL;
    size_t toks_cap = 0;
    WinCand *wins = NULL;
    size_t wins_cap = 0;
    size_t step_chars = (size_t)(window_chars / 2);

    for (Py_ssize_t i = 0; i < n_docs; i++) {
        const char *txt = ptrs[i];
        size_t tlen = lens[i];
        if (!txt || tlen < 40) continue;

        /* 1. Single-pass linear tokenization with O(1) first-byte query filter */
        size_t tn = 0;
        size_t p = 0;
        int prev_qid = -1;
        char buf[48];
        while (p < tlen) {
            while (p < tlen && !g_tok_lut[(unsigned char)txt[p]]) p++;
            if (p >= tlen) break;
            size_t tstart = p;
            size_t blen = 0;
            while (p < tlen) {
                unsigned char c = (unsigned char)txt[p];
                if (g_tok_lut[c]) {
                    if (blen < 39) buf[blen++] = (char)g_lower_lut[c];
                    p++;
                } else if ((c == '.' || c == '-') && p + 1 < tlen && g_tok_lut[(unsigned char)txt[p + 1]]) {
                    if (blen < 39) buf[blen++] = (char)c;
                    p++;
                } else {
                    break;
                }
            }
            if (blen >= 2 && !is_stopword(buf, blen)) {
                int qid = -1;
                if (q_first[(unsigned char)buf[0]]) {
                    buf[blen] = '\0';
                    blen = stem_token(buf, blen);
                    uint64_t h = fnv1a_64(buf, blen);
                    qid = qhm_lookup(&qmap, h);
                }
                if (tn >= toks_cap) {
                    size_t nc = toks_cap > 0 ? toks_cap * 2 : 1024;
                    PassageTok *nt = (PassageTok *)realloc(toks, nc * sizeof(PassageTok));
                    if (!nt) break;
                    toks = nt;
                    toks_cap = nc;
                }
                int8_t bg_id = (prev_qid >= 0 && qid >= 0) ? bg_lut[prev_qid][qid] : -1;
                toks[tn].start = (uint32_t)tstart;
                toks[tn].end = (uint32_t)p;
                toks[tn].q_id = (int8_t)qid;
                toks[tn].bg_prev_id = bg_id;
                tn++;
                prev_qid = qid;
            }
        }

        /* 2. Phase 1: Pure-integer two-pointer O(1)-amortized sweep to tighten best_sc lower bound */
        double best_sc = -1.0;
        double best_cv = 0.0;
        size_t best_s = 0, best_e = 0;
        size_t wn = 0;

        int tf[24] = {0};
        int bg_tf[24] = {0};
        int hits = 0;
        int total_tf = 0;
        int bg_hits = 0;
        size_t L = 0, R = 0;
        size_t pos = 0;

        while (pos < tlen) {
            size_t ws = pos;
            if (ws > 0) {
                while (ws < tlen && !isspace((unsigned char)txt[ws])) ws++;
                while (ws < tlen && isspace((unsigned char)txt[ws])) ws++;
            }
            if (ws >= tlen) break;
            size_t we = ws + (size_t)window_chars;
            if (we > tlen) we = tlen;
            else {
                size_t back = we;
                while (back > ws + 100 && !isspace((unsigned char)txt[back])) back--;
                if (back > ws + 100) we = back;
            }

            size_t plen = we - ws;
            if (plen >= 40) {
                while (R < tn && toks[R].start < we) {
                    int qid = toks[R].q_id;
                    if (qid >= 0) {
                        int prev_c = tf[qid]++;
                        if (prev_c == 0) hits++;
                        if (prev_c < 4) total_tf++;
                    }
                    if (R > L) {
                        int bg = toks[R].bg_prev_id;
                        if (bg >= 0 && bg_tf[bg]++ == 0) bg_hits++;
                    }
                    R++;
                }
                while (L < R && toks[L].start < ws) {
                    int qid = toks[L].q_id;
                    if (qid >= 0) {
                        int new_c = --tf[qid];
                        if (new_c == 0) hits--;
                        if (new_c < 4) total_tf--;
                    }
                    if (L + 1 < R) {
                        int bg = toks[L + 1].bg_prev_id;
                        if (bg >= 0 && --bg_tf[bg] == 0) bg_hits--;
                    }
                    L++;
                }

                size_t p_cnt = R - L;
                double cov = uq_n > 0 ? (double)hits / (double)uq_n : 0.0;
                double bg_ratio = (hits >= 2 && qbg_n > 0) ? (double)bg_hits / (double)qbg_n : 0.0;
                double density = (hits > 0 && p_cnt > 0) ? ((double)total_tf / (double)(p_cnt + 12)) * 0.7 : 0.0;
                double lex_base = cov * 0.56 + bg_ratio * 0.24 + density;
                double clamped = lex_base > 0.995 ? 0.995 : lex_base;
                if (clamped > best_sc) {
                    best_sc = clamped;
                    best_cv = cov;
                    best_s = ws;
                    best_e = we;
                }
                if (wn >= wins_cap) {
                    size_t nc = wins_cap > 0 ? wins_cap * 2 : 128;
                    WinCand *nw = (WinCand *)realloc(wins, nc * sizeof(WinCand));
                    if (!nw) break;
                    wins = nw;
                    wins_cap = nc;
                }
                wins[wn].ws = ws;
                wins[wn].we = we;
                wins[wn].lex_base = lex_base;
                wins[wn].cov = cov;
                wins[wn].hits = hits;
                wn++;
            }
            if (we >= tlen) break;
            pos += step_chars;
        }

        /* 3. Phase 2: Exact branch-and-bound refinement only on windows that can beat tightened best_sc */
        for (size_t w = 0; w < wn; w++) {
            double lex_base = wins[w].lex_base;
            double cov = wins[w].cov;
            int whits = wins[w].hits;
            int can_phrase = (whits >= 2 && qlen >= 5);
            int can_fuzzy = (cov < 0.8 && (whits > 0 || best_sc < 0.35));
            double max_possible = lex_base + (can_phrase ? 0.28 : 0.0) + (can_fuzzy ? 0.25 : 0.0);
            if (max_possible <= best_sc) continue;
            size_t ws = wins[w].ws;
            size_t plen = wins[w].we - ws;
            double phrase = (can_phrase && contains_ci(txt + ws, plen, query, (size_t)qlen)) ? 0.28 : 0.0;
            double fuzzy = 0.0;
            if (can_fuzzy && (lex_base + phrase + 0.25 > best_sc)) {
                fuzzy = tg_recall(&q_tg, txt + ws, plen) * 0.25;
            }
            double sc = lex_base + phrase + fuzzy;
            if (sc > 0.995) sc = 0.995;
            if (sc > best_sc) {
                best_sc = sc;
                best_cv = cov;
                best_s = ws;
                best_e = wins[w].we;
            }
        }

        results[i].scanned = (int)wn;
        if (best_sc > 0.0 && best_e > best_s) {
            size_t raw_l = best_e - best_s;
            char *clean = (char *)malloc(raw_l + 1);
            size_t cl = 0;
            for (size_t k = 0; k < raw_l; k++) {
                char c = txt[best_s + k];
                if (c == '\n' || c == '\r' || c == '\t' || c == '#' || c == '*' || c == '`') c = ' ';
                if (c == ' ' && (cl == 0 || clean[cl - 1] == ' ')) continue;
                clean[cl++] = c;
            }
            while (cl > 0 && clean[cl - 1] == ' ') cl--;
            clean[cl] = '\0';
            results[i].best_text = clean;
            results[i].best_len = cl;
            results[i].best_score = best_sc;
            results[i].best_cov = best_cv;
        }
    }

    free(toks);
    free(wins);
    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New((Py_ssize_t)n_docs);
    for (Py_ssize_t i = 0; i < n_docs; i++) {
        PyObject *d = PyDict_New();
        PyObject *ot = PyUnicode_FromStringAndSize(results[i].best_text ? results[i].best_text : "", (Py_ssize_t)results[i].best_len);
        PyObject *os = PyFloat_FromDouble(floor(results[i].best_score * 1000.0 + 0.5) / 1000.0);
        PyObject *oc = PyFloat_FromDouble(floor(results[i].best_cov * 1000.0 + 0.5) / 1000.0);
        PyObject *on = PyLong_FromLong(results[i].scanned);
        PyDict_SetItem(d, g_keys.best_passage, ot); Py_DECREF(ot);
        PyDict_SetItem(d, g_keys.passage_score, os); Py_DECREF(os);
        PyDict_SetItem(d, g_keys.passage_coverage, oc); Py_DECREF(oc);
        PyDict_SetItem(d, g_keys.passages_scanned, on); Py_DECREF(on);
        PyList_SetItem(out, i, d);
        free(results[i].best_text);
    }

    free(ptrs);
    free(lens);
    free(results);
    return out;
}

/* ---------- Native C99 MDX / JSX Clutter Stripper ---------- */
static inline int is_mdx_html_tag(const char *name, size_t len) {
    if (len == 0 || len > 10) return 0;
    unsigned char c0 = g_lower_lut[(unsigned char)name[0]];
    switch (len) {
        case 1: return c0 == 'p' || c0 == 'a';
        case 2:
            if (c0 == 'b') return ascii_strncasecmp(name, "br", 2) == 0;
            if (c0 == 'h') return ascii_strncasecmp(name, "hr", 2) == 0;
            if (c0 == 't') return ascii_strncasecmp(name, "tr", 2) == 0 || ascii_strncasecmp(name, "td", 2) == 0 || ascii_strncasecmp(name, "th", 2) == 0;
            if (c0 == 'u') return ascii_strncasecmp(name, "ul", 2) == 0;
            if (c0 == 'o') return ascii_strncasecmp(name, "ol", 2) == 0;
            if (c0 == 'l') return ascii_strncasecmp(name, "li", 2) == 0;
            return 0;
        case 3:
            if (c0 == 'd') return ascii_strncasecmp(name, "div", 3) == 0;
            if (c0 == 'i') return ascii_strncasecmp(name, "img", 3) == 0;
            if (c0 == 'n') return ascii_strncasecmp(name, "nav", 3) == 0;
            if (c0 == 's') return ascii_strncasecmp(name, "svg", 3) == 0 || ascii_strncasecmp(name, "sup", 3) == 0 || ascii_strncasecmp(name, "sub", 3) == 0;
            if (c0 == 'k') return ascii_strncasecmp(name, "kbd", 3) == 0;
            return 0;
        case 4:
            if (c0 == 's') return ascii_strncasecmp(name, "span", 4) == 0;
            if (c0 == 'p') return ascii_strncasecmp(name, "path", 4) == 0;
            if (c0 == 'm') return ascii_strncasecmp(name, "mark", 4) == 0;
            if (c0 == 'a') return ascii_strncasecmp(name, "abbr", 4) == 0;
            return 0;
        case 5:
            if (c0 == 'a') return ascii_strncasecmp(name, "aside", 5) == 0 || ascii_strncasecmp(name, "audio", 5) == 0;
            if (c0 == 'v') return ascii_strncasecmp(name, "video", 5) == 0;
            if (c0 == 't') return ascii_strncasecmp(name, "table", 5) == 0 || ascii_strncasecmp(name, "thead", 5) == 0 || ascii_strncasecmp(name, "tbody", 5) == 0;
            if (c0 == 's') return ascii_strncasecmp(name, "small", 5) == 0;
            return 0;
        case 6:
            if (c0 == 's') return ascii_strncasecmp(name, "source", 6) == 0;
            if (c0 == 'f') return ascii_strncasecmp(name, "figure", 6) == 0 || ascii_strncasecmp(name, "footer", 6) == 0;
            if (c0 == 'h') return ascii_strncasecmp(name, "header", 6) == 0;
            if (c0 == 'i') return ascii_strncasecmp(name, "iframe", 6) == 0;
            if (c0 == 'c') return ascii_strncasecmp(name, "center", 6) == 0;
            return 0;
        case 7:
            if (c0 == 'd') return ascii_strncasecmp(name, "details", 7) == 0;
            if (c0 == 's') return ascii_strncasecmp(name, "summary", 7) == 0 || ascii_strncasecmp(name, "section", 7) == 0;
            if (c0 == 'p') return ascii_strncasecmp(name, "picture", 7) == 0;
            if (c0 == 'a') return ascii_strncasecmp(name, "article", 7) == 0;
            return 0;
        case 10:
            return c0 == 'f' && ascii_strncasecmp(name, "figcaption", 10) == 0;
        default:
            return 0;
    }
}

static int count_brace_delta(const char *s, size_t len) {
    int delta = 0;
    char q = 0;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (q) {
            if (c == '\\' && i + 1 < len) { i++; continue; }
            if (c == q) q = 0;
        } else {
            if (c == '\'' || c == '"' || c == '`') q = c;
            else if (c == '{') delta++;
            else if (c == '}') delta--;
        }
    }
    return delta;
}

static inline int is_esm_import_line(const char *s, size_t len, int *multiline_out) {
    if (len < 8 || s[0] != 'i' || memcmp(s, "import ", 7) != 0) return 0;
    *multiline_out = 0;
    size_t p = 7;
    while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
    if (p >= len) return 0;
    int looks_esm = 0;
    if (s[p] == '{' || s[p] == '*' || s[p] == '\'' || s[p] == '"') {
        looks_esm = 1;
    } else if (len - p >= 5 && memcmp(s + p, "type ", 5) == 0) {
        looks_esm = 1;
    } else if (contains_ci(s + p, len - p, " from '", 7) ||
               contains_ci(s + p, len - p, " from \"", 7)) {
        looks_esm = 1;
    }
    if (!looks_esm) return 0;
    int delta = count_brace_delta(s, len);
    if (delta > 0) *multiline_out = 1;
    return 1;
}

static inline int is_esm_export_line(const char *s, size_t len, int *brace_delta_out) {
    if (len < 8 || s[0] != 'e' || memcmp(s, "export ", 7) != 0) return 0;
    *brace_delta_out = 0;
    const char *r = s + 7;
    size_t rlen = len - 7;
    int matched = 0;
    switch (r[0]) {
        case 'd': matched = (rlen >= 8 && memcmp(r, "default ", 8) == 0); break;
        case 'c': matched = (rlen >= 6 && memcmp(r, "const ", 6) == 0); break;
        case 'l': matched = (rlen >= 4 && memcmp(r, "let ", 4) == 0); break;
        case 'v': matched = (rlen >= 4 && memcmp(r, "var ", 4) == 0); break;
        case 'f': matched = (rlen >= 9 && memcmp(r, "function ", 9) == 0); break;
        case 'a': matched = (rlen >= 15 && memcmp(r, "async function ", 15) == 0); break;
        case 't': matched = (rlen >= 5 && memcmp(r, "type ", 5) == 0); break;
        case 'i': matched = (rlen >= 10 && memcmp(r, "interface ", 10) == 0); break;
        case '{': matched = 1; break;
        case '*': matched = (rlen >= 2 && r[1] == ' '); break;
        default: break;
    }
    if (!matched) return 0;
    *brace_delta_out = count_brace_delta(s, len);
    return 1;
}

static void c_clean_mdx(const char *src, size_t len, StrBuf *out) {
    sb_init(out, len < 65536 ? len + 64 : (len + 64 < 524288 ? len + 64 : 524288));
    if (!src || len == 0) return;

    size_t pos = 0;
    /* Strip UTF-8 BOM */
    if (len >= 3 && (unsigned char)src[0] == 0xEF &&
        (unsigned char)src[1] == 0xBB && (unsigned char)src[2] == 0xBF) {
        pos = 3;
    }
    /* Skip leading blank lines */
    while (pos < len && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
        pos++;
    }

    /* Strip YAML frontmatter --- ... --- (bounded to first 80 lines) */
    if (pos + 3 <= len && memcmp(src + pos, "---", 3) == 0) {
        size_t fm_p = pos + 3;
        while (fm_p < len && (src[fm_p] == ' ' || src[fm_p] == '\t' || src[fm_p] == '\r')) fm_p++;
        if (fm_p < len && src[fm_p] == '\n') {
            fm_p++;
            int lines_checked = 0;
            int found_close = 0;
            while (fm_p < len && lines_checked < 80) {
                size_t ls = fm_p;
                const char *nl = (const char *)memchr(src + fm_p, '\n', len - fm_p);
                size_t le = nl ? (size_t)(nl - src) : len;
                fm_p = nl ? le + 1 : len;
                if (le > ls && src[le - 1] == '\r') le--;
                size_t t0 = ls;
                while (t0 < le && (src[t0] == ' ' || src[t0] == '\t')) t0++;
                size_t t1 = le;
                while (t1 > t0 && (src[t1 - 1] == ' ' || src[t1 - 1] == '\t')) t1--;
                if (t1 - t0 == 3 && (memcmp(src + t0, "---", 3) == 0 || memcmp(src + t0, "...", 3) == 0)) {
                    found_close = 1;
                    break;
                }
                lines_checked++;
            }
            if (found_close) {
                pos = fm_p;
            }
        }
    }

    int in_fence = 0;
    char fence_ch = 0;
    int in_html_cmt = 0;
    int in_jsx_cmt = 0;
    int in_jsx_tag = 0;
    int jsx_brace_depth = 0;
    char jsx_quote = 0;
    int jsx_lines = 0;
    int in_esm = 0;
    int esm_brace_depth = 0;
    int esm_lines = 0;
    int consec_blank = 0;

    StrBuf line_out;
    sb_init(&line_out, 256);

    while (pos < len) {
        size_t ls = pos;
        const char *nl = (const char *)memchr(src + pos, '\n', len - pos);
        size_t le = nl ? (size_t)(nl - src) : len;
        pos = nl ? le + 1 : len;
        if (le > ls && src[le - 1] == '\r') le--;

        const char *line = src + ls;
        size_t llen = le - ls;

        size_t ltrim = 0;
        while (ltrim < llen && (line[ltrim] == ' ' || line[ltrim] == '\t')) ltrim++;
        size_t rtrim = llen;
        while (rtrim > ltrim && (line[rtrim - 1] == ' ' || line[rtrim - 1] == '\t')) rtrim--;
        const char *tline = line + ltrim;
        size_t tlen = rtrim - ltrim;

        /* Inside fenced code block: emit verbatim! */
        if (in_fence > 0) {
            if (ltrim <= 3 && tlen >= (size_t)in_fence && tline[0] == fence_ch) {
                int all_same = 1;
                for (size_t k = 1; k < tlen; k++) {
                    if (tline[k] != fence_ch) { all_same = 0; break; }
                }
                if (all_same) {
                    in_fence = 0;
                    fence_ch = 0;
                }
            }
            sb_puts(out, line, llen);
            sb_putc(out, '\n');
            consec_blank = 0;
            continue;
        }

        /* Opening code fence */
        if (tlen >= 3 && (tline[0] == '`' || tline[0] == '~')) {
            char fc = tline[0];
            size_t fc_n = 0;
            while (fc_n < tlen && tline[fc_n] == fc) fc_n++;
            if (fc_n >= 3) {
                in_fence = (int)fc_n;
                fence_ch = fc;
                in_jsx_tag = 0;
                in_esm = 0;
                sb_puts(out, tline, tlen);
                sb_putc(out, '\n');
                consec_blank = 0;
                continue;
            }
        }

        /* Multi-line ESM import/export continuation */
        if (in_esm) {
            esm_lines++;
            esm_brace_depth += count_brace_delta(tline, tlen);
            int ends_import = (in_esm == 1) && (contains_ci(tline, tlen, "from '", 6) ||
                                                contains_ci(tline, tlen, "from \"", 6) ||
                                                (tlen > 0 && tline[tlen - 1] == ';'));
            int ends_export = (in_esm == 2) && (esm_brace_depth <= 0);
            if (ends_import || ends_export || esm_lines >= 20) {
                in_esm = 0;
                esm_brace_depth = 0;
                esm_lines = 0;
            }
            continue;
        }

        /* Single or opening ESM import/export */
        if (!in_html_cmt && !in_jsx_cmt && !in_jsx_tag && tlen > 0) {
            int ml_imp = 0;
            if (tline[0] == 'i' && is_esm_import_line(tline, tlen, &ml_imp)) {
                if (ml_imp) { in_esm = 1; esm_brace_depth = 1; esm_lines = 0; }
                continue;
            }
            int exp_delta = 0;
            if (tline[0] == 'e' && is_esm_export_line(tline, tlen, &exp_delta)) {
                if (exp_delta > 0) { in_esm = 2; esm_brace_depth = exp_delta; esm_lines = 0; }
                continue;
            }
            /* Admonition fence lines (:::tip, :::note, :::) */
            if (tline[0] == ':' && tlen >= 3 && tline[1] == ':' && tline[2] == ':') {
                continue;
            }
        }

        /* Blank line */
        if (tlen == 0 && !in_html_cmt && !in_jsx_cmt && !in_jsx_tag) {
            if (out->len > 0 && consec_blank == 0) {
                sb_putc(out, '\n');
                consec_blank = 1;
            }
            continue;
        }

        /* Zero-copy SIMD fast path: lines with no '<' and no '{' need zero JSX/comment parsing */
        if (!in_html_cmt && !in_jsx_cmt && !in_jsx_tag &&
            !memchr(line, '<', rtrim) && !memchr(line, '{', rtrim)) {
            sb_puts(out, line, rtrim);
            sb_putc(out, '\n');
            consec_blank = 0;
            continue;
        }

        /* Strip inline HTML/JSX comments and MDX/JSX wrapper tags */
        line_out.len = 0;
        line_out.data[0] = '\0';
        int in_inline_code = 0;
        int stripped_something = 0;

        size_t i = 0;
        while (i < llen) {
            if (in_html_cmt) {
                const char *gt = (const char *)memchr(line + i, '>', llen - i);
                if (!gt) { i = llen; stripped_something = 1; break; }
                size_t gpos = (size_t)(gt - line);
                if (gpos >= 2 && line[gpos - 1] == '-' && line[gpos - 2] == '-') {
                    in_html_cmt = 0;
                }
                i = gpos + 1;
                stripped_something = 1;
                continue;
            }
            if (in_jsx_cmt) {
                const char *rb = (const char *)memchr(line + i, '}', llen - i);
                if (!rb) { i = llen; stripped_something = 1; break; }
                size_t rpos = (size_t)(rb - line);
                if (rpos >= 2 && line[rpos - 1] == '/' && line[rpos - 2] == '*') {
                    in_jsx_cmt = 0;
                }
                i = rpos + 1;
                stripped_something = 1;
                continue;
            }
            if (in_jsx_tag) {
                char ch = line[i++];
                stripped_something = 1;
                if (jsx_quote) {
                    if (ch == '\\' && i < llen) { i++; continue; }
                    if (ch == jsx_quote) jsx_quote = 0;
                } else {
                    if (ch == '"' || ch == '\'') jsx_quote = ch;
                    else if (ch == '{') jsx_brace_depth++;
                    else if (ch == '}' && jsx_brace_depth > 0) jsx_brace_depth--;
                    else if (ch == '>' && jsx_brace_depth == 0) {
                        in_jsx_tag = 0;
                        jsx_lines = 0;
                    }
                }
                continue;
            }

            char c = line[i];
            if (c == '`') {
                in_inline_code = !in_inline_code;
                sb_putc(&line_out, c);
                i++;
                continue;
            }
            if (!in_inline_code) {
                if (c == '<' && i + 3 < llen && line[i + 1] == '!' && line[i + 2] == '-' && line[i + 3] == '-') {
                    in_html_cmt = 1;
                    stripped_something = 1;
                    i += 4;
                    continue;
                }
                if (c == '{' && i + 2 < llen && line[i + 1] == '/' && line[i + 2] == '*') {
                    in_jsx_cmt = 1;
                    stripped_something = 1;
                    i += 3;
                    continue;
                }
                if (c == '<') {
                    size_t p = i + 1;
                    int closing = 0;
                    if (p < llen && line[p] == '/') { closing = 1; p++; }
                    size_t ns = p;
                    while (p < llen && (g_alnum_lut[(unsigned char)line[p]] || line[p] == '.' || line[p] == '_' || line[p] == '-')) p++;
                    size_t nlen = p - ns;
                    int valid_delim = (p >= llen || line[p] == ' ' || line[p] == '\t' || line[p] == '>' || line[p] == '/');
                    int prev_is_alnum = (i > 0 && g_alnum_lut[(unsigned char)line[i - 1]]);
                    int is_jsx_comp = (nlen >= 1 && line[ns] >= 'A' && line[ns] <= 'Z' && valid_delim && (!prev_is_alnum || closing));
                    int is_html_wrap = (nlen >= 1 && is_mdx_html_tag(line + ns, nlen) && valid_delim);
                    /* React fragment <> or </> */
                    int is_fragment = (nlen == 0 && p < llen && line[p] == '>' && !prev_is_alnum);

                    if (is_jsx_comp || is_html_wrap || is_fragment) {
                        int is_br = (nlen == 2 && ascii_strncasecmp(line + ns, "br", 2) == 0);
                        stripped_something = 1;
                        in_jsx_tag = 1;
                        jsx_brace_depth = 0;
                        jsx_quote = 0;
                        jsx_lines = 0;
                        i = p;
                        if (is_br && line_out.len > 0 && line_out.data[line_out.len - 1] != ' ') {
                            sb_putc(&line_out, ' ');
                        }
                        continue;
                    }
                }
            }
            /* Bulk-copy contiguous plain run up to next '`', '<', or '{' */
            size_t rstart = i++;
            while (i < llen) {
                char nc = line[i];
                if (nc == '`' || (!in_inline_code && (nc == '<' || nc == '{'))) break;
                i++;
            }
            sb_puts(&line_out, line + rstart, i - rstart);
        }

        if (in_jsx_tag) {
            jsx_lines++;
            if (jsx_lines > 15) { in_jsx_tag = 0; jsx_lines = 0; jsx_quote = 0; jsx_brace_depth = 0; }
        }

        /* Trim trailing spaces from cleaned line */
        while (line_out.len > 0 && (line_out.data[line_out.len - 1] == ' ' || line_out.data[line_out.len - 1] == '\t')) {
            line_out.len--;
        }
        line_out.data[line_out.len] = '\0';

        /* If line had only stripped tags/comments, skip without emitting blank bloat */
        size_t lo_trim = 0;
        while (lo_trim < line_out.len && (line_out.data[lo_trim] == ' ' || line_out.data[lo_trim] == '\t')) lo_trim++;
        if (lo_trim >= line_out.len) {
            if (!stripped_something && out->len > 0 && consec_blank == 0) {
                sb_putc(out, '\n');
                consec_blank = 1;
            }
            continue;
        }

        /* If a tag wrapped indented markdown text (e.g. inside <Tabs><Tab>), un-indent 2-4 leading spaces safely */
        if (lo_trim > 0 && lo_trim <= 4 && out->len > 0 &&
            (line_out.data[lo_trim] == '#' || line_out.data[lo_trim] == '`' || line_out.data[lo_trim] == '-')) {
            sb_puts(out, line_out.data + lo_trim, line_out.len - lo_trim);
        } else {
            sb_puts(out, line_out.data, line_out.len);
        }
        sb_putc(out, '\n');
        consec_blank = 0;
    }

    sb_free(&line_out);
    while (out->len > 0 && (out->data[out->len - 1] == '\n' || out->data[out->len - 1] == ' ')) {
        out->data[--out->len] = '\0';
    }
}

/* ---------- Python Binding: clean_mdx(markdown) ---------- */
static PyObject *py_clean_mdx(PyObject *self, PyObject *args) {
    (void)self;
    const char *md = NULL;
    Py_ssize_t md_len = 0;
    if (!PyArg_ParseTuple(args, "s#", &md, &md_len)) return NULL;

    StrBuf cleaned;
    Py_BEGIN_ALLOW_THREADS
    c_clean_mdx(md, (size_t)md_len, &cleaned);
    Py_END_ALLOW_THREADS

    PyObject *out = PyUnicode_FromStringAndSize(cleaned.data, (Py_ssize_t)cleaned.len);
    sb_free(&cleaned);
    return out;
}

/* ---------- Native C99 Atomic Code Snippet Extractor (mode="code") ---------- */
static const char *canon_lang(const char *lang, size_t len) {
    if (!lang || len == 0) return "";
    if ((len == 2 && ascii_strncasecmp(lang, "ts", 2) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "tsx", 3) == 0) ||
        (len == 10 && ascii_strncasecmp(lang, "typescript", 10) == 0)) return "ts";
    if ((len == 2 && ascii_strncasecmp(lang, "js", 2) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "jsx", 3) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "mjs", 3) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "cjs", 3) == 0) ||
        (len == 10 && ascii_strncasecmp(lang, "javascript", 10) == 0)) return "js";
    if ((len == 2 && ascii_strncasecmp(lang, "py", 2) == 0) ||
        (len == 6 && ascii_strncasecmp(lang, "python", 6) == 0) ||
        (len == 7 && ascii_strncasecmp(lang, "python3", 7) == 0)) return "py";
    if ((len == 2 && ascii_strncasecmp(lang, "sh", 2) == 0) ||
        (len == 4 && ascii_strncasecmp(lang, "bash", 4) == 0) ||
        (len == 5 && ascii_strncasecmp(lang, "shell", 5) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "zsh", 3) == 0) ||
        (len == 7 && ascii_strncasecmp(lang, "console", 7) == 0) ||
        (len == 8 && ascii_strncasecmp(lang, "terminal", 8) == 0)) return "sh";
    if ((len == 3 && ascii_strncasecmp(lang, "yml", 3) == 0) ||
        (len == 4 && ascii_strncasecmp(lang, "yaml", 4) == 0)) return "yaml";
    if ((len == 2 && ascii_strncasecmp(lang, "rs", 2) == 0) ||
        (len == 4 && ascii_strncasecmp(lang, "rust", 4) == 0)) return "rs";
    if ((len == 3 && ascii_strncasecmp(lang, "cpp", 3) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "c++", 3) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "cxx", 3) == 0)) return "cpp";
    if ((len == 2 && ascii_strncasecmp(lang, "go", 2) == 0) ||
        (len == 6 && ascii_strncasecmp(lang, "golang", 6) == 0)) return "go";
    if ((len == 2 && ascii_strncasecmp(lang, "rb", 2) == 0) ||
        (len == 4 && ascii_strncasecmp(lang, "ruby", 4) == 0)) return "rb";
    if ((len == 2 && ascii_strncasecmp(lang, "md", 2) == 0) ||
        (len == 3 && ascii_strncasecmp(lang, "mdx", 3) == 0) ||
        (len == 8 && ascii_strncasecmp(lang, "markdown", 8) == 0)) return "md";
    return NULL;
}

static int lang_matches_filter(const char *lang, size_t llen, const char *flt, size_t flen) {
    if (flen == 0) return 1;
    if (llen == 0) return 0;
    if (llen == flen && ascii_strncasecmp(lang, flt, llen) == 0) return 1;
    const char *cl = canon_lang(lang, llen);
    const char *cf = canon_lang(flt, flen);
    if (cl && cf && cl[0] != '\0' && strcmp(cl, cf) == 0) return 1;
    return 0;
}

/* Extract the final 1-2 concise explanation sentences right before a code fence */
static void extract_tail_sentences(const char *prose, size_t plen, StrBuf *out, size_t max_chars) {
    out->len = 0;
    out->data[0] = '\0';
    if (!prose || plen == 0) return;

    /* Clean markdown links [label](url) -> label and collapse whitespace */
    StrBuf flat;
    sb_init(&flat, plen + 16);
    size_t i = 0;
    while (i < plen) {
        if (prose[i] == '[') {
            size_t rb = i + 1;
            while (rb < plen && prose[rb] != ']' && prose[rb] != '\n') rb++;
            if (rb + 1 < plen && prose[rb] == ']' && prose[rb + 1] == '(') {
                size_t rp = rb + 2;
                while (rp < plen && prose[rp] != ')' && prose[rp] != '\n') rp++;
                if (rp < plen && prose[rp] == ')') {
                    for (size_t k = i + 1; k < rb; k++) {
                        char ch = prose[k];
                        if (ch == '*' || ch == '_') continue;
                        if (ch == ' ' && (flat.len == 0 || flat.data[flat.len - 1] == ' ')) continue;
                        sb_putc(&flat, ch);
                    }
                    i = rp + 1;
                    continue;
                }
            }
        }
        char ch = prose[i++];
        if (ch == '\r' || ch == '\n' || ch == '\t') ch = ' ';
        if (ch == '*') continue;
        if (ch == '>' && (flat.len == 0 || flat.data[flat.len - 1] == ' ') && (i < plen && prose[i] == ' ')) continue;
        if (ch == ' ' && (flat.len == 0 || flat.data[flat.len - 1] == ' ')) continue;
        sb_putc(&flat, ch);
    }
    while (flat.len > 0 && flat.data[flat.len - 1] == ' ') flat.data[--flat.len] = '\0';
    if (flat.len < 12) { sb_free(&flat); return; }

    /* Locate up to 32 sentence end offsets */
    size_t s_starts[32];
    size_t s_ends[32];
    int s_cnt = 0;
    size_t cur = 0;
    while (cur < flat.len && s_cnt < 32) {
        while (cur < flat.len && (flat.data[cur] == ' ' || flat.data[cur] == '-')) cur++;
        if (cur >= flat.len) break;
        size_t st = cur;
        while (cur < flat.len) {
            char c = flat.data[cur];
            if ((c == '.' || c == '!' || c == '?') &&
                (cur + 1 >= flat.len || flat.data[cur + 1] == ' ')) {
                cur++;
                break;
            }
            cur++;
        }
        size_t en = cur;
        while (en > st && flat.data[en - 1] == ' ') en--;
        if (en - st >= 12) {
            s_starts[s_cnt] = st;
            s_ends[s_cnt] = en;
            s_cnt++;
        }
    }

    if (s_cnt == 0) {
        size_t take = flat.len > max_chars ? max_chars : flat.len;
        sb_puts(out, flat.data, take);
        sb_free(&flat);
        return;
    }

    int first_pick = s_cnt - 1;
    if (s_cnt >= 2) {
        size_t combined = (s_ends[s_cnt - 1] - s_starts[s_cnt - 1]) + 1 +
                          (s_ends[s_cnt - 2] - s_starts[s_cnt - 2]);
        if (combined <= max_chars) first_pick = s_cnt - 2;
    }
    for (int k = first_pick; k < s_cnt; k++) {
        if (out->len > 0) sb_putc(out, ' ');
        size_t slen = s_ends[k] - s_starts[k];
        if (out->len + slen > max_chars) {
            slen = (max_chars > out->len) ? (max_chars - out->len) : 0;
        }
        sb_puts(out, flat.data + s_starts[k], slen);
    }
    sb_free(&flat);
}

typedef struct {
    char *heading;
    size_t heading_len;
    char *desc;
    size_t desc_len;
    char lang[32];
    size_t lang_len;
    char *code;
    size_t code_len;
    char *markdown;
    size_t markdown_len;
    int code_lines;
    int est_tokens;
    uint64_t code_hash;
    double score;
} CodeSnippet;

static PyObject *py_extract_code_snippets(PyObject *self, PyObject *args) {
    (void)self;
    const char *md = NULL;
    Py_ssize_t md_len = 0;
    const char *query = "";
    Py_ssize_t qlen = 0;
    int max_tokens = 3500;
    int max_snippets = 10;
    const char *lang_flt = "";
    Py_ssize_t lang_flen = 0;
    if (!PyArg_ParseTuple(args, "s#|s#iis#", &md, &md_len, &query, &qlen,
                          &max_tokens, &max_snippets, &lang_flt, &lang_flen)) {
        return NULL;
    }
    if (max_tokens < 250) max_tokens = 250;
    if (max_snippets < 1) max_snippets = 1;
    if (max_snippets > 24) max_snippets = 24;

    CodeSnippet *snips = NULL;
    size_t snip_n = 0, snip_cap = 0;
    int *picked_idx = NULL;
    int picked_n = 0;

    Py_BEGIN_ALLOW_THREADS
    StrBuf cleaned;
    c_clean_mdx(md, (size_t)md_len, &cleaned);

    char h_stack[4][140];
    size_t h_lens[4] = {0, 0, 0, 0};
    memset(h_stack, 0, sizeof(h_stack));

    StrBuf cur_prose, cur_code, cur_desc;
    sb_init(&cur_prose, 512);
    sb_init(&cur_code, 1024);
    sb_init(&cur_desc, 300);

    int in_fence = 0;
    char fence_ch = 0;
    char cur_lang[32] = {0};
    size_t cur_lang_len = 0;
    int cur_code_lines = 0;

    size_t pos = 0;
    while (pos < cleaned.len) {
        size_t ls = pos;
        while (pos < cleaned.len && cleaned.data[pos] != '\n') pos++;
        size_t le = pos;
        if (pos < cleaned.len && cleaned.data[pos] == '\n') pos++;

        const char *line = cleaned.data + ls;
        size_t llen = le - ls;
        size_t ltrim = 0;
        while (ltrim < llen && (line[ltrim] == ' ' || line[ltrim] == '\t')) ltrim++;
        size_t rtrim = llen;
        while (rtrim > ltrim && (line[rtrim - 1] == ' ' || line[rtrim - 1] == '\t')) rtrim--;
        const char *tline = line + ltrim;
        size_t tlen = rtrim - ltrim;

        if (in_fence > 0) {
            int is_close = 0;
            if (ltrim <= 3 && tlen >= (size_t)in_fence) {
                is_close = 1;
                for (size_t k = 0; k < tlen; k++) {
                    if (tline[k] != fence_ch) { is_close = 0; break; }
                }
            }
            if (is_close) {
                in_fence = 0;
                fence_ch = 0;
                /* Trim leading/trailing blank newlines in code */
                size_t cs = 0;
                while (cs < cur_code.len && (cur_code.data[cs] == '\n' || cur_code.data[cs] == '\r')) cs++;
                size_t ce = cur_code.len;
                while (ce > cs && (cur_code.data[ce - 1] == '\n' || cur_code.data[ce - 1] == '\r' ||
                                   cur_code.data[ce - 1] == ' ' || cur_code.data[ce - 1] == '\t')) ce--;
                size_t clen = ce - cs;
                if (clen >= 12 && snip_n < 256 &&
                    lang_matches_filter(cur_lang, cur_lang_len, lang_flt, (size_t)lang_flen)) {
                    uint64_t chash = fnv1a_64(cur_code.data + cs, clen);
                    int dup = 0;
                    for (size_t d = 0; d < snip_n; d++) {
                        if (snips[d].code_hash == chash) { dup = 1; break; }
                    }
                    if (!dup) {
                        /* Compose concise heading path */
                        char hbuf[220];
                        size_t hlen = 0;
                        int deepest = -1;
                        for (int lv = 3; lv >= 0; lv--) {
                            if (h_lens[lv] > 0) { deepest = lv; break; }
                        }
                        if (deepest < 0) {
                            memcpy(hbuf, "Code Example", 13);
                            hlen = 12;
                        } else if (deepest >= 1 && h_lens[deepest - 1] > 0 &&
                                   h_lens[deepest - 1] + h_lens[deepest] + 3 < sizeof(hbuf)) {
                            memcpy(hbuf, h_stack[deepest - 1], h_lens[deepest - 1]);
                            hlen = h_lens[deepest - 1];
                            memcpy(hbuf + hlen, " > ", 3);
                            hlen += 3;
                            memcpy(hbuf + hlen, h_stack[deepest], h_lens[deepest]);
                            hlen += h_lens[deepest];
                            hbuf[hlen] = '\0';
                        } else {
                            hlen = h_lens[deepest] < sizeof(hbuf) - 1 ? h_lens[deepest] : sizeof(hbuf) - 1;
                            memcpy(hbuf, h_stack[deepest], hlen);
                            hbuf[hlen] = '\0';
                        }

                        extract_tail_sentences(cur_prose.data, cur_prose.len, &cur_desc, 260);

                        /* Format Context7-style atomic markdown snippet */
                        StrBuf md_block;
                        sb_init(&md_block, hlen + cur_desc.len + clen + 48);
                        sb_put_cstr(&md_block, "### ");
                        sb_puts(&md_block, hbuf, hlen);
                        sb_putc(&md_block, '\n');
                        if (cur_desc.len > 0) {
                            sb_puts(&md_block, cur_desc.data, cur_desc.len);
                            sb_put_cstr(&md_block, "\n\n");
                        } else {
                            sb_putc(&md_block, '\n');
                        }
                        sb_put_cstr(&md_block, "```");
                        if (cur_lang_len > 0) sb_puts(&md_block, cur_lang, cur_lang_len);
                        sb_putc(&md_block, '\n');
                        sb_puts(&md_block, cur_code.data + cs, clen);
                        sb_put_cstr(&md_block, "\n```");

                        if (snip_n >= snip_cap) {
                            snip_cap = snip_cap == 0 ? 16 : snip_cap * 2;
                            snips = (CodeSnippet *)realloc(snips, snip_cap * sizeof(CodeSnippet));
                        }
                        CodeSnippet *sp = &snips[snip_n++];
                        sp->heading = (char *)malloc(hlen + 1);
                        memcpy(sp->heading, hbuf, hlen + 1);
                        sp->heading_len = hlen;
                        sp->desc = (char *)malloc(cur_desc.len + 1);
                        memcpy(sp->desc, cur_desc.data, cur_desc.len + 1);
                        sp->desc_len = cur_desc.len;
                        memcpy(sp->lang, cur_lang, cur_lang_len + 1);
                        sp->lang_len = cur_lang_len;
                        sp->code = (char *)malloc(clen + 1);
                        memcpy(sp->code, cur_code.data + cs, clen);
                        sp->code[clen] = '\0';
                        sp->code_len = clen;
                        sp->markdown = (char *)malloc(md_block.len + 1);
                        memcpy(sp->markdown, md_block.data, md_block.len + 1);
                        sp->markdown_len = md_block.len;
                        sp->code_lines = cur_code_lines;
                        sp->est_tokens = (int)((md_block.len + 3) / 4);
                        sp->code_hash = chash;
                        sp->score = 0.0;
                        sb_free(&md_block);
                    }
                }
                cur_code.len = 0;
                cur_code.data[0] = '\0';
                cur_code_lines = 0;
                cur_prose.len = 0;
                cur_prose.data[0] = '\0';
                continue;
            }
            if (cur_code.len < 6000) {
                sb_puts(&cur_code, line, llen);
                sb_putc(&cur_code, '\n');
            }
            if (tlen > 0) cur_code_lines++;
            continue;
        }

        /* Outside code fence: detect opening fence */
        if (tlen >= 3 && (tline[0] == '`' || tline[0] == '~')) {
            char fc = tline[0];
            size_t fc_n = 0;
            while (fc_n < tlen && tline[fc_n] == fc) fc_n++;
            if (fc_n >= 3) {
                in_fence = (int)fc_n;
                fence_ch = fc;
                cur_code.len = 0;
                cur_code.data[0] = '\0';
                cur_code_lines = 0;
                /* Extract language identifier token from info string */
                size_t lp = fc_n;
                while (lp < tlen && (tline[lp] == ' ' || tline[lp] == '\t')) lp++;
                size_t ls0 = lp;
                while (lp < tlen && (isalnum((unsigned char)tline[lp]) || tline[lp] == '+' || tline[lp] == '#' || tline[lp] == '-' || tline[lp] == '_')) lp++;
                cur_lang_len = lp - ls0;
                if (cur_lang_len >= sizeof(cur_lang)) cur_lang_len = sizeof(cur_lang) - 1;
                for (size_t k = 0; k < cur_lang_len; k++) {
                    unsigned char ch = (unsigned char)tline[ls0 + k];
                    cur_lang[k] = (ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : (char)ch;
                }
                cur_lang[cur_lang_len] = '\0';
                continue;
            }
        }

        /* Heading line (# .. ####) */
        if (tlen >= 2 && tline[0] == '#') {
            size_t hc = 0;
            while (hc < tlen && hc < 4 && tline[hc] == '#') hc++;
            if (hc >= 1 && hc <= 4 && hc < tlen && tline[hc] == ' ') {
                size_t hs = hc + 1;
                while (hs < tlen && tline[hs] == ' ') hs++;
                size_t hl = tlen - hs;
                if (hl >= 138) hl = 138;
                int lv = (int)hc - 1;
                memcpy(h_stack[lv], tline + hs, hl);
                h_stack[lv][hl] = '\0';
                h_lens[lv] = hl;
                for (int clear_lv = lv + 1; clear_lv < 4; clear_lv++) {
                    h_stack[clear_lv][0] = '\0';
                    h_lens[clear_lv] = 0;
                }
                cur_prose.len = 0;
                cur_prose.data[0] = '\0';
                continue;
            }
        }

        /* Accumulate rolling prose right before code blocks (keep tail <= 900 bytes) */
        if (tlen > 0) {
            if (cur_prose.len > 900) {
                size_t drop = cur_prose.len - 600;
                memmove(cur_prose.data, cur_prose.data + drop, cur_prose.len - drop + 1);
                cur_prose.len -= drop;
            }
            if (cur_prose.len > 0) sb_putc(&cur_prose, ' ');
            sb_puts(&cur_prose, tline, tlen);
        }
    }

    sb_free(&cur_prose);
    sb_free(&cur_code);
    sb_free(&cur_desc);
    sb_free(&cleaned);

    /* Score extracted snippets against query in C */
    if (snip_n > 0) {
        HashArena arena;
        ha_init(&arena, 512);
        size_t q_off = arena.count;
        size_t q_cnt = tokenize_hashes_into(query, (size_t)qlen, &arena, 24, 0);
        if (q_cnt == 0 && qlen > 0) {
            q_cnt = tokenize_hashes_into(query, (size_t)qlen, &arena, 24, 1);
        }
        uint64_t uniq_q[24];
        int uq_n = 0;
        for (size_t i = 0; i < q_cnt && uq_n < 24; i++) {
            uint64_t h = arena.hashes[q_off + i];
            int dup = 0;
            for (int j = 0; j < uq_n; j++) if (uniq_q[j] == h) { dup = 1; break; }
            if (!dup) uniq_q[uq_n++] = h;
        }
        TrigramSet q_tg;
        tg_build(&q_tg, query, (size_t)qlen);
        int query_wants_install = (qlen >= 4 && (contains_ci(query, (size_t)qlen, "install", 7) ||
                                                 contains_ci(query, (size_t)qlen, "setup", 5)));

        for (size_t i = 0; i < snip_n; i++) {
            CodeSnippet *sp = &snips[i];
            arena.count = 0;
            size_t h_off = arena.count;
            size_t h_cnt = tokenize_hashes_into(sp->heading, sp->heading_len, &arena, 32, 0);
            size_t d_off = arena.count;
            size_t d_cnt = tokenize_hashes_into(sp->desc, sp->desc_len, &arena, 64, 0);
            size_t c_off = arena.count;
            size_t c_scan = sp->code_len > 2000 ? 2000 : sp->code_len;
            size_t c_cnt = tokenize_hashes_into(sp->code, c_scan, &arena, 180, 0);

            double sc = 0.0;
            if (uq_n > 0) {
                int hh = 0, dh = 0, ch = 0, any_h = 0;
                for (int q = 0; q < uq_n; q++) {
                    uint64_t qh = uniq_q[q];
                    int ih = count_slice_hits(arena.hashes + h_off, h_cnt, qh) > 0;
                    int id = count_slice_hits(arena.hashes + d_off, d_cnt, qh) > 0;
                    int ic = count_slice_hits(arena.hashes + c_off, c_cnt, qh) > 0;
                    if (ih) hh++;
                    if (id) dh++;
                    if (ic) ch++;
                    if (ih || id || ic) any_h++;
                }
                double cov = (double)any_h / (double)uq_n;
                double hcov = (double)hh / (double)uq_n;
                double dcov = (double)dh / (double)uq_n;
                double ccov = (double)ch / (double)uq_n;
                double phrase = 0.0;
                if (qlen >= 4) {
                    if (contains_ci(sp->heading, sp->heading_len, query, (size_t)qlen)) phrase = 0.40;
                    else if (contains_ci(sp->desc, sp->desc_len, query, (size_t)qlen) ||
                             contains_ci(sp->code, c_scan, query, (size_t)qlen)) phrase = 0.25;
                }
                double fuzzy = 0.0;
                if (cov < 0.9) {
                    double fh = tg_recall(&q_tg, sp->heading, sp->heading_len);
                    double fc = tg_recall(&q_tg, sp->code, c_scan > 600 ? 600 : c_scan);
                    fuzzy = (fh > fc ? fh : fc) * 0.28;
                }
                sc = cov * 0.85 + hcov * 0.95 + dcov * 0.55 + ccov * 0.70 + phrase + fuzzy;
            } else {
                sc = 0.50 + 0.08 / (1.0 + (double)i);
            }

            /* Prefer rich runnable code over 1-line install boilerplate */
            if (sp->code_lines >= 3 && sp->code_len >= 60) sc += 0.24;
            else if (sp->code_lines <= 2 && !query_wants_install &&
                     (contains_ci(sp->code, sp->code_len, "npm install", 11) ||
                      contains_ci(sp->code, sp->code_len, "pip install", 11) ||
                      contains_ci(sp->code, sp->code_len, "yarn add", 8) ||
                      contains_ci(sp->code, sp->code_len, "bun add", 7))) {
                sc -= 0.16;
            }
            if (sp->desc_len >= 24) sc += 0.08;
            if (sp->lang_len > 0 && qlen >= 2 && contains_ci(query, (size_t)qlen, sp->lang, sp->lang_len)) {
                sc += 0.20;
            }
            if (sc < 0.05) sc = 0.05;
            sp->score = sc;
        }
        ha_free(&arena);

        /* Greedy select top snippets within max_tokens */
        picked_idx = (int *)malloc((size_t)max_snippets * sizeof(int));
        int *used = (int *)calloc(snip_n, sizeof(int));
        int used_tokens = 0;

        for (size_t step = 0; step < snip_n && picked_n < max_snippets; step++) {
            int best = -1;
            double best_sc = -1e9;
            for (size_t i = 0; i < snip_n; i++) {
                if (used[i]) continue;
                if (snips[i].score > best_sc) { best_sc = snips[i].score; best = (int)i; }
            }
            if (best < 0) break;
            used[best] = 1;
            if (used_tokens + snips[best].est_tokens > max_tokens && picked_n > 0) continue;
            picked_idx[picked_n++] = best;
            used_tokens += snips[best].est_tokens;
            if (used_tokens >= max_tokens) break;
        }
        free(used);
    }
    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New((Py_ssize_t)picked_n);
    if (out) {
        for (int i = 0; i < picked_n; i++) {
            CodeSnippet *sp = &snips[picked_idx[i]];
            PyObject *d = PyDict_New();
            PyObject *oh = PyUnicode_FromStringAndSize(sp->heading, (Py_ssize_t)sp->heading_len);
            PyObject *od = PyUnicode_FromStringAndSize(sp->desc, (Py_ssize_t)sp->desc_len);
            PyObject *ol = PyUnicode_FromStringAndSize(sp->lang, (Py_ssize_t)sp->lang_len);
            PyObject *oc = PyUnicode_FromStringAndSize(sp->code, (Py_ssize_t)sp->code_len);
            PyObject *om = PyUnicode_FromStringAndSize(sp->markdown, (Py_ssize_t)sp->markdown_len);
            PyObject *ot = PyLong_FromLong(sp->est_tokens);
            PyObject *os = PyFloat_FromDouble(floor(sp->score * 1000.0 + 0.5) / 1000.0);
            PyDict_SetItemString(d, "heading", oh); Py_XDECREF(oh);
            PyDict_SetItemString(d, "description", od); Py_XDECREF(od);
            PyDict_SetItemString(d, "language", ol); Py_XDECREF(ol);
            PyDict_SetItemString(d, "code", oc); Py_XDECREF(oc);
            PyDict_SetItemString(d, "markdown", om); Py_XDECREF(om);
            PyDict_SetItemString(d, "est_tokens", ot); Py_XDECREF(ot);
            PyDict_SetItemString(d, "score", os); Py_XDECREF(os);
            PyList_SetItem(out, (Py_ssize_t)i, d);
        }
    }

    free(picked_idx);
    for (size_t i = 0; i < snip_n; i++) {
        free(snips[i].heading);
        free(snips[i].desc);
        free(snips[i].code);
        free(snips[i].markdown);
    }
    free(snips);
    return out;
}

/* ============================================================================
 * Native C99 PDF Layout & Markdown Structurer (v5.0)
 * Accepts (left, bottom, right, top, font_size, font_weight, text) spans from
 * pypdfium2 (C++ PDFium) and reconstructs clean Markdown with:
 *   - Ligature normalization (fi/fl/ff/ffi/ffl) & PDFium \x02 soft-hyphen join
 *   - Margin page-number & vertical-watermark filtering
 *   - Horizontal XY-cut + 2-column reading order (full-width bands + L/R cols)
 *   - Aligned multi-column Markdown table detection
 *   - Font-size & weight heading hierarchy (#, ##, ###) and paragraph reflow
 * ============================================================================ */

/* A text cut in the middle of a character is no valid UTF-8: show a mark there instead of failing (a NULL here crashed the process). */
static PyObject *utf8_text(const char *t) { return PyUnicode_DecodeUTF8(t, (Py_ssize_t)strlen(t), "replace"); }

#define PDF_MAX_COLS 24

typedef struct {
    double left;
    double bottom;
    double right;
    double top;
    double eff_h;
    double box_h;
    int weight;
    int soft_hyphen;
    char *text;
    size_t len;
} PdfSpan;

typedef struct {
    double left;
    double y;
    double right;
} PdfHRule;

typedef struct {
    double x;
    double bottom;
    double top;
} PdfVRule;

typedef struct {
    const PdfHRule *h;
    int hn;
    const PdfVRule *v;
    int vn;
} PdfRules;

typedef struct {
    double left;
    double right;
    char *text;
    size_t len;
    int soft_hyphen;
} PdfCell;

typedef struct {
    double left;
    double right;
    double bottom;
    double top;
    double y_mid;
    double eff_h;
    double box_h;
    int max_weight;
    int bold_chars;
    int total_chars;
    int ends_soft_hyphen;
    PdfCell *cells;
    int cell_n;
    int cell_cap;
    char *full_text;
    size_t full_len;
} PdfLine;

typedef struct {
    int ncols;
    int nrows;
    int page;
    char **cols;
    char ***rows;
    double bbox[4];
} PdfTableOut;

typedef struct {
    PdfTableOut *items;
    int count;
    int cap;
} PdfTableVec;

static void pdf_table_vec_init(PdfTableVec *tv) {
    tv->items = NULL;
    tv->count = 0;
    tv->cap = 0;
}

static void pdf_table_vec_free(PdfTableVec *tv) {
    for (int i = 0; i < tv->count; i++) {
        PdfTableOut *t = &tv->items[i];
        for (int c = 0; c < t->ncols; c++) free(t->cols[c]);
        free(t->cols);
        for (int r = 0; r < t->nrows; r++) {
            for (int c = 0; c < t->ncols; c++) free(t->rows[r][c]);
            free(t->rows[r]);
        }
        free(t->rows);
    }
    free(tv->items);
    tv->items = NULL;
    tv->count = 0;
    tv->cap = 0;
}

static PdfTableOut *pdf_table_vec_push(PdfTableVec *tv) {
    if (tv->count >= tv->cap) {
        int nc = tv->cap > 0 ? tv->cap * 2 : 8;
        tv->items = (PdfTableOut *)realloc(tv->items, (size_t)nc * sizeof(PdfTableOut));
        tv->cap = nc;
    }
    PdfTableOut *t = &tv->items[tv->count++];
    memset(t, 0, sizeof(PdfTableOut));
    return t;
}

static char *pdf_strdup_len(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1);
    if (!p) return NULL;
    if (len > 0 && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static void pdf_normalize_span_text(const char *src, size_t src_len, char **out_text, size_t *out_len, int *out_soft_hyphen) {
    StrBuf sb;
    sb_init(&sb, src_len + 16);
    int soft_hyph = 0;
    size_t i = 0;
    while (i < src_len) {
        unsigned char c = (unsigned char)src[i];
        if (c == 0x02) {
            soft_hyph = 1;
            i++;
            continue;
        }
        /* UTF-8 NBSP (C2 A0) -> space */
        if (c == 0xC2 && i + 1 < src_len && (unsigned char)src[i + 1] == 0xA0) {
            if (sb.len > 0 && sb.data[sb.len - 1] != ' ') sb_putc(&sb, ' ');
            i += 2;
            continue;
        }
        /* UTF-8 soft hyphen (C2 AD) */
        if (c == 0xC2 && i + 1 < src_len && (unsigned char)src[i + 1] == 0xAD) {
            soft_hyph = 1;
            i += 2;
            continue;
        }
        /* UTF-8 Latin ligatures: EF AC 80..84 (ff, fi, fl, ffi, ffl) */
        if (c == 0xEF && i + 2 < src_len && (unsigned char)src[i + 1] == 0xAC) {
            unsigned char b2 = (unsigned char)src[i + 2];
            if (b2 == 0x80) { sb_puts(&sb, "ff", 2); i += 3; continue; }
            if (b2 == 0x81) { sb_puts(&sb, "fi", 2); i += 3; continue; }
            if (b2 == 0x82) { sb_puts(&sb, "fl", 2); i += 3; continue; }
            if (b2 == 0x83) { sb_puts(&sb, "ffi", 3); i += 3; continue; }
            if (b2 == 0x84) { sb_puts(&sb, "ffl", 3); i += 3; continue; }
        }
        if (c == '\r' || c == '\n' || c == '\t') {
            if (sb.len > 0 && sb.data[sb.len - 1] != ' ') sb_putc(&sb, ' ');
            i++;
            continue;
        }
        if (c < 0x20) {
            i++;
            continue;
        }
        if (c == ' ') {
            if (sb.len > 0 && sb.data[sb.len - 1] != ' ') sb_putc(&sb, ' ');
            i++;
            continue;
        }
        sb_putc(&sb, (char)c);
        i++;
    }
    while (sb.len > 0 && sb.data[sb.len - 1] == ' ') sb.len--;
    sb.data[sb.len] = '\0';
    *out_text = sb.data;
    *out_len = sb.len;
    *out_soft_hyphen = soft_hyph;
}

static int pdf_is_margin_page_number(const char *s, size_t len) {
    if (len == 0 || len > 18) return 0;
    size_t digits = 0, letters = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') digits++;
        else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) letters++;
        else if (c != ' ' && c != '-' && c != '/' && c != '|' && c != '.') return 0;
    }
    if (digits >= 1 && letters == 0) return 1;
    if (digits >= 1 && len <= 12 && ascii_strncasecmp(s, "page ", 5) == 0) return 1;
    return 0;
}

static int pdf_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int pdf_cmp_span_y(const void *a, const void *b) {
    const PdfSpan *sa = *(const PdfSpan * const *)a;
    const PdfSpan *sb = *(const PdfSpan * const *)b;
    double ya = 0.5 * (sa->top + sa->bottom);
    double yb = 0.5 * (sb->top + sb->bottom);
    if (fabs(ya - yb) > 2.5) return (yb > ya) - (yb < ya);
    return (sa->left > sb->left) - (sa->left < sb->left);
}

static int pdf_cmp_span_x(const void *a, const void *b) {
    const PdfSpan *sa = *(const PdfSpan * const *)a;
    const PdfSpan *sb = *(const PdfSpan * const *)b;
    if (sa->left != sb->left) return (sa->left > sb->left) - (sa->left < sb->left);
    return (sb->top > sa->top) - (sb->top < sa->top);
}

static void pdf_free_lines(PdfLine *lines, int line_n) {
    for (int i = 0; i < line_n; i++) {
        for (int c = 0; c < lines[i].cell_n; c++) free(lines[i].cells[c].text);
        free(lines[i].cells);
        free(lines[i].full_text);
    }
    free(lines);
}

static int pdf_is_keep_hyphen_prefix(const char *s, size_t len) {
    /* Preserve intentional compound hyphens like pre-train, fine-tuned, self-attention */
    static const char *KEEP[] = {
        "pre", "non", "sub", "re", "co", "multi", "self", "fine", "task", "real",
        "cross", "well", "high", "low", "two", "three", "open", "full", "half",
        "end", "state", "long", "short", "left", "right", "word", "token", "layer",
        "feature", "model", "zero", "few", "one", "auto", "semi", "post", "inter",
        "intra", "down", "up", "in", "out", "over", "under", "bi", "uni", "de", NULL
    };
    if (len < 2 || s[len - 1] != '-') return 0;
    size_t wend = len - 1;
    size_t wstart = wend;
    while (wstart > 0 && isalpha((unsigned char)s[wstart - 1])) wstart--;
    size_t wlen = wend - wstart;
    if (wlen < 2 || wlen > 8) return 0;
    for (int i = 0; KEEP[i] != NULL; i++) {
        if (strlen(KEEP[i]) == wlen && ascii_strncasecmp(s + wstart, KEEP[i], wlen) == 0) {
            return 1;
        }
    }
    return 0;
}

static int pdf_is_bullet_line(const char *s, size_t len) {
    if (len < 3) return 0;
    if ((s[0] == '-' || s[0] == '*') && s[1] == ' ') return 1;
    /* UTF-8 bullet U+2022 (E2 80 A2), en-dash (E2 80 93), circle/square */
    if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x80 &&
        ((unsigned char)s[2] == 0xA2 || (unsigned char)s[2] == 0x93)) return 1;
    if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x97 &&
        ((unsigned char)s[2] == 0xA6 || (unsigned char)s[2] == 0xAA)) return 1;
    return 0;
}

static int pdf_looks_like_numbered_heading(const char *s, size_t len) {
    if (len < 4 || len > 82) return 0;
    size_t i = 0;
    if (!(s[i] >= '1' && s[i] <= '9')) return 0;
    while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.')) i++;
    if (i == 0 || i >= len || s[i] != ' ') return 0;
    while (i < len && s[i] == ' ') i++;
    if (i >= len || !(s[i] >= 'A' && s[i] <= 'Z')) return 0;
    if (s[len - 1] == '.' || s[len - 1] == ',' || s[len - 1] == ';') return 0;
    return 1;
}

static void pdf_append_escaped_cell(StrBuf *out, const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '|') sb_puts(out, "\\|", 2);
        else if (s[i] == '\n' || s[i] == '\r') sb_putc(out, ' ');
        else sb_putc(out, s[i]);
    }
}

static int pdf_cmp_hrule_y(const void *a, const void *b) {
    double ya = ((const PdfHRule *)a)->y;
    double yb = ((const PdfHRule *)b)->y;
    return (ya > yb) - (ya < yb);
}

static int pdf_cmp_vrule_x(const void *a, const void *b) {
    double xa = ((const PdfVRule *)a)->x;
    double xb = ((const PdfVRule *)b)->x;
    return (xa > xb) - (xa < xb);
}

static int pdf_has_vrule_between(const PdfRules *rules, double x1, double x2, double y_mid) {
    if (!rules || !rules->v || rules->vn <= 0) return 0;
    double lo_x = x1 - 1.5;
    double hi_x = x2 + 1.5;
    int lo = 0, hi = rules->vn;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (rules->v[mid].x < lo_x) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < rules->vn; i++) {
        const PdfVRule *vr = &rules->v[i];
        if (vr->x > hi_x) break;
        if (y_mid >= vr->bottom - 3.5 && y_mid <= vr->top + 3.5) {
            return 1;
        }
    }
    return 0;
}

static int pdf_has_hrule_between(const PdfRules *rules, double y_lo, double y_hi, double x_mid) {
    if (!rules || !rules->h || rules->hn <= 0) return 0;
    double lo_y = y_lo + 1.0;
    double hi_y = y_hi - 1.0;
    int lo = 0, hi = rules->hn;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (rules->h[mid].y <= lo_y) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < rules->hn; i++) {
        const PdfHRule *hr = &rules->h[i];
        if (hr->y >= hi_y) break;
        if (hr->left <= x_mid + 4.0 && hr->right >= x_mid - 4.0) {
            return 1;
        }
    }
    return 0;
}

static int pdf_is_currency_or_sign_prefix(const char *s, size_t len) {
    if (len == 0 || len > 4) return 0;
    if (len == 1 && (s[0] == '$' || s[0] == '(' || s[0] == '+' || s[0] == '-')) return 1;
    if (len == 2 && (ascii_strncasecmp(s, "Rp", 2) == 0 || ((unsigned char)s[0] == 0xC2 && ((unsigned char)s[1] == 0xA3 || (unsigned char)s[1] == 0xA5 || (unsigned char)s[1] == 0xB1)))) return 1;
    /* UTF-8 Euro E2 82 AC */
    if (len == 3 && (unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x82 && (unsigned char)s[2] == 0xAC) return 1;
    return 0;
}

static int pdf_is_year_token(const char *s, size_t len) {
    if (len != 4) return 0;
    if (!((s[0] == '1' && s[1] == '9') || (s[0] == '2' && s[1] == '0'))) return 0;
    return isdigit((unsigned char)s[2]) && isdigit((unsigned char)s[3]);
}

static int pdf_is_numeric_cell(const char *s, size_t len) {
    if (!s || len == 0) return 0;
    /* Pure dash / placeholder */
    if (len == 1 && (s[0] == '-' || s[0] == '*')) return 1;
    if (len == 3 && (unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x80 && ((unsigned char)s[2] == 0x93 || (unsigned char)s[2] == 0x94)) return 1;
    if (len == 3 && ascii_strncasecmp(s, "n/a", 3) == 0) return 1;
    if (pdf_is_year_token(s, len)) return 0; /* treat standalone 4-digit years as header-friendly */

    size_t digits = 0, letters = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') digits++;
        else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) letters++;
    }
    if (digits == 0) return 0;
    if (letters == 0) return 1;
    /* Compact numbers / units like 100K, 2.5M, 10^6, 3.5s, 1/4" */
    if (digits >= letters && len <= 16) return 1;
    return 0;
}

static int pdf_str_contains_ci(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) return 0;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (ascii_strncasecmp(hay + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

static int pdf_looks_like_math_line(const char *s, size_t len) {
    if (!s || len == 0) return 0;
    if (pdf_str_contains_ci(s, len, "Concat(") ||
        pdf_str_contains_ci(s, len, "MultiHead(") ||
        pdf_str_contains_ci(s, len, "Softmax(") ||
        pdf_str_contains_ci(s, len, "Attention(") ||
        pdf_str_contains_ci(s, len, "sin(") ||
        pdf_str_contains_ci(s, len, "cos(") ||
        pdf_str_contains_ci(s, len, "where head")) {
        return 1;
    }
    /* Inline equation with " = " unless it's engineering spec like "PSI" or "MPa" */
    if (pdf_str_contains_ci(s, len, " = ") &&
        !pdf_str_contains_ci(s, len, "psi") &&
        !pdf_str_contains_ci(s, len, "mpa")) {
        return 1;
    }
    return 0;
}

static void pdf_build_lines(PdfSpan **spans, int n, const PdfRules *rules, PdfLine **out_lines, int *out_n) {
    *out_lines = NULL;
    *out_n = 0;
    if (n <= 0) return;

    qsort(spans, (size_t)n, sizeof(PdfSpan *), pdf_cmp_span_y);

    PdfLine *lines = (PdfLine *)calloc((size_t)n, sizeof(PdfLine));
    int line_n = 0;

    int i = 0;
    while (i < n) {
        int grp_start = i;
        double ref_y = 0.5 * (spans[i]->top + spans[i]->bottom);
        double ref_bh = spans[i]->box_h;
        i++;
        while (i < n) {
            double cy = 0.5 * (spans[i]->top + spans[i]->bottom);
            double tol = fmax(ref_bh, spans[i]->box_h) * 0.52;
            if (tol < 2.8) tol = 2.8;
            if (tol > 8.5) tol = 8.5;
            if (fabs(cy - ref_y) <= tol) {
                i++;
            } else {
                break;
            }
        }
        int grp_n = i - grp_start;
        qsort(spans + grp_start, (size_t)grp_n, sizeof(PdfSpan *), pdf_cmp_span_x);

        PdfLine *ln = &lines[line_n++];
        ln->left = spans[grp_start]->left;
        ln->right = spans[grp_start]->right;
        ln->bottom = spans[grp_start]->bottom;
        ln->top = spans[grp_start]->top;
        ln->eff_h = spans[grp_start]->eff_h;
        ln->box_h = spans[grp_start]->box_h;
        ln->max_weight = spans[grp_start]->weight;
        ln->cell_cap = grp_n > 4 ? grp_n : 4;
        ln->cells = (PdfCell *)calloc((size_t)ln->cell_cap, sizeof(PdfCell));

        /* Compute line-level weighted box_h and y_mid upfront for accurate gap thresholds */
        double sum_h_w = 0.0, sum_bh_w = 0.0, sum_w = 0.0;
        for (int k = 0; k < grp_n; k++) {
            PdfSpan *sp = spans[grp_start + k];
            if (sp->left < ln->left) ln->left = sp->left;
            if (sp->right > ln->right) ln->right = sp->right;
            if (sp->bottom < ln->bottom) ln->bottom = sp->bottom;
            if (sp->top > ln->top) ln->top = sp->top;
            if (sp->weight > ln->max_weight) ln->max_weight = sp->weight;
            sum_h_w += sp->eff_h * (double)sp->len;
            sum_bh_w += sp->box_h * (double)sp->len;
            sum_w += (double)sp->len;
            ln->total_chars += (int)sp->len;
            if (sp->weight >= 600) ln->bold_chars += (int)sp->len;
        }
        if (sum_w > 0.0) {
            ln->eff_h = sum_h_w / sum_w;
            ln->box_h = sum_bh_w / sum_w;
        }
        ln->y_mid = 0.5 * (ln->top + ln->bottom);
        double vh = ln->box_h;
        if (vh < 5.0) vh = 5.0;
        if (vh > 24.0) vh = 24.0;

        StrBuf cur_cell, full_sb;
        sb_init(&cur_cell, 128);
        sb_init(&full_sb, 128);

        double cell_left = spans[grp_start]->left;
        double cell_right = spans[grp_start]->right;
        int cell_soft_hyph = 0;

        for (int k = 0; k < grp_n; k++) {
            PdfSpan *sp = spans[grp_start + k];
            if (k == 0) {
                sb_puts(&cur_cell, sp->text, sp->len);
                cell_soft_hyph = sp->soft_hyphen;
                sb_puts(&full_sb, sp->text, sp->len);
            } else {
                double gap = sp->left - cell_right;
                int vrule_cut = pdf_has_vrule_between(rules, cell_right, sp->left, ln->y_mid);
                int curr_glue = (!vrule_cut && pdf_is_currency_or_sign_prefix(cur_cell.data, cur_cell.len) && gap < fmax(vh * 1.9, 14.0));
                double cell_gap_thresh = fmax(vh * 0.64, 5.4);

                if ((vrule_cut || (!curr_glue && gap > cell_gap_thresh)) && cur_cell.len > 0) {
                    if (ln->cell_n >= ln->cell_cap) {
                        ln->cell_cap *= 2;
                        ln->cells = (PdfCell *)realloc(ln->cells, (size_t)ln->cell_cap * sizeof(PdfCell));
                    }
                    PdfCell *c = &ln->cells[ln->cell_n++];
                    c->left = cell_left;
                    c->right = cell_right;
                    c->text = pdf_strdup_len(cur_cell.data, cur_cell.len);
                    c->len = cur_cell.len;
                    c->soft_hyphen = cell_soft_hyph;

                    cur_cell.len = 0;
                    cur_cell.data[0] = '\0';
                    cell_left = sp->left;
                    sb_puts(&cur_cell, sp->text, sp->len);
                    cell_soft_hyph = sp->soft_hyphen;

                    if (full_sb.len > 0 && full_sb.data[full_sb.len - 1] != ' ') sb_putc(&full_sb, ' ');
                    sb_puts(&full_sb, sp->text, sp->len);
                } else {
                    int both_digits = (cur_cell.len > 0 && isdigit((unsigned char)cur_cell.data[cur_cell.len - 1]) &&
                                       sp->len > 0 && isdigit((unsigned char)sp->text[0]));
                    double sp_thresh = both_digits ? fmax(vh * 0.36, 3.0) : fmax(vh * 0.22, 1.8);
                    int need_space = (gap > sp_thresh);
                    if (need_space && cur_cell.len > 0 && cur_cell.data[cur_cell.len - 1] != ' ' &&
                        sp->len > 0 && sp->text[0] != ' ' && sp->text[0] != ',' && sp->text[0] != '.' &&
                        sp->text[0] != ';' && sp->text[0] != ':' && sp->text[0] != ')') {
                        sb_putc(&cur_cell, ' ');
                        if (full_sb.len > 0 && full_sb.data[full_sb.len - 1] != ' ') sb_putc(&full_sb, ' ');
                    }
                    sb_puts(&cur_cell, sp->text, sp->len);
                    sb_puts(&full_sb, sp->text, sp->len);
                    cell_soft_hyph = sp->soft_hyphen;
                }
                if (sp->right > cell_right) cell_right = sp->right;
            }
        }
        if (cur_cell.len > 0) {
            if (ln->cell_n >= ln->cell_cap) {
                ln->cell_cap *= 2;
                ln->cells = (PdfCell *)realloc(ln->cells, (size_t)ln->cell_cap * sizeof(PdfCell));
            }
            PdfCell *c = &ln->cells[ln->cell_n++];
            c->left = cell_left;
            c->right = cell_right;
            c->text = pdf_strdup_len(cur_cell.data, cur_cell.len);
            c->len = cur_cell.len;
            c->soft_hyphen = cell_soft_hyph;
        }
        ln->ends_soft_hyphen = cell_soft_hyph;
        ln->full_text = full_sb.data;
        ln->full_len = full_sb.len;
        sb_free(&cur_cell);
    }

    *out_lines = lines;
    *out_n = line_n;
}

typedef struct {
    double l;
    double r;
} PdfInterval;

static int pdf_cmp_interval(const void *a, const void *b) {
    const PdfInterval *ia = (const PdfInterval *)a;
    const PdfInterval *ib = (const PdfInterval *)b;
    if (ia->l != ib->l) return (ia->l > ib->l) - (ia->l < ib->l);
    return (ia->r > ib->r) - (ia->r < ib->r);
}

static int pdf_emit_table_region(
    const PdfLine *lines,
    int r_start,
    int r_end,
    double x_min,
    double x_max,
    double body_h,
    const PdfRules *rules,
    const PdfLine *spanner_line,
    StrBuf *md,
    PdfTableVec *table_vec,
    int *table_count
) {
    int run_len = r_end - r_start;
    if (run_len < 2) return 0;

    /* Compute region bbox & count active rows and cells inside [x_min, x_max] */
    double reg_l = 1e9, reg_r = -1e9, reg_b = 1e9, reg_t = -1e9;
    int multi_rows = 0;
    int total_cells = 0;
    double sum_vh = 0.0;
    int vh_n = 0;

    for (int r = r_start; r < r_end; r++) {
        int rc = 0;
        for (int ci = 0; ci < lines[r].cell_n; ci++) {
            const PdfCell *cell = &lines[r].cells[ci];
            double cmid = 0.5 * (cell->left + cell->right);
            if (cmid < x_min || cmid > x_max) continue;
            if (cell->left < reg_l) reg_l = cell->left;
            if (cell->right > reg_r) reg_r = cell->right;
            rc++;
            total_cells++;
        }
        if (rc > 0) {
            if (lines[r].bottom < reg_b) reg_b = lines[r].bottom;
            if (lines[r].top > reg_t) reg_t = lines[r].top;
            sum_vh += lines[r].box_h;
            vh_n++;
        }
        if (rc >= 2) multi_rows++;
    }
    if (multi_rows < 2 || total_cells < 4 || reg_r <= reg_l) return 0;
    double vh = vh_n > 0 ? (sum_vh / (double)vh_n) : body_h;
    if (vh < 5.0) vh = 5.0;
    double reg_w = reg_r - reg_l;

    /* 1. Build global column X-bands via interval-overlap clustering (ignoring full-width spanning cells) */
    PdfInterval *ivs = (PdfInterval *)malloc((size_t)total_cells * sizeof(PdfInterval));
    int iv_n = 0;
    for (int r = r_start; r < r_end; r++) {
        int rc = 0;
        for (int ci = 0; ci < lines[r].cell_n; ci++) {
            double cmid = 0.5 * (lines[r].cells[ci].left + lines[r].cells[ci].right);
            if (cmid >= x_min && cmid <= x_max) rc++;
        }
        if (rc < 2) continue; /* skip single-cell section/spanner rows when discovering column bands */
        for (int ci = 0; ci < lines[r].cell_n; ci++) {
            const PdfCell *cell = &lines[r].cells[ci];
            double cmid = 0.5 * (cell->left + cell->right);
            if (cmid < x_min || cmid > x_max) continue;
            if (rc == 2 && (cell->right - cell->left) > reg_w * 0.65 && cell->left > reg_l + reg_w * 0.15) continue;
            ivs[iv_n].l = cell->left;
            ivs[iv_n].r = cell->right;
            iv_n++;
        }
    }
    if (iv_n < 2) { free(ivs); return 0; }
    qsort(ivs, (size_t)iv_n, sizeof(PdfInterval), pdf_cmp_interval);

    double col_l[PDF_MAX_COLS];
    double col_r[PDF_MAX_COLS];
    int ncols = 0;
    double merge_tol = fmax(vh * 0.35, 2.5);
    double reg_ymid = 0.5 * (reg_b + reg_t);

    for (int k = 0; k < iv_n; k++) {
        if (ncols == 0) {
            col_l[0] = ivs[k].l;
            col_r[0] = ivs[k].r;
            ncols = 1;
        } else {
            double gap = ivs[k].l - col_r[ncols - 1];
            int separated_by_vrule = (gap >= -1.5) && pdf_has_vrule_between(rules, col_r[ncols - 1], ivs[k].l, reg_ymid);
            if (!separated_by_vrule && gap <= merge_tol) {
                if (ivs[k].r > col_r[ncols - 1]) col_r[ncols - 1] = ivs[k].r;
            } else {
                if (ncols >= PDF_MAX_COLS) {
                    /* Merge overflow into last column */
                    if (ivs[k].r > col_r[ncols - 1]) col_r[ncols - 1] = ivs[k].r;
                } else {
                    col_l[ncols] = ivs[k].l;
                    col_r[ncols] = ivs[k].r;
                    ncols++;
                }
            }
        }
    }
    free(ivs);
    if (ncols < 2 || ncols > PDF_MAX_COLS) return 0;

    /* 2. Build raw grid (nrows_raw x ncols), assigning each cell by max X-overlap (handles L/R/center alignment!) */
    StrBuf **grid = (StrBuf **)calloc((size_t)run_len, sizeof(StrBuf *));
    int *row_is_single = (int *)calloc((size_t)run_len, sizeof(int));
    int *row_orig = (int *)calloc((size_t)run_len, sizeof(int));
    int gn = 0;

    for (int r = r_start; r < r_end; r++) {
        int rc = 0;
        for (int ci = 0; ci < lines[r].cell_n; ci++) {
            double cmid = 0.5 * (lines[r].cells[ci].left + lines[r].cells[ci].right);
            if (cmid >= x_min && cmid <= x_max) rc++;
        }
        if (rc == 0) continue;

        grid[gn] = (StrBuf *)calloc((size_t)ncols, sizeof(StrBuf));
        for (int c = 0; c < ncols; c++) sb_init(&grid[gn][c], 24);
        row_is_single[gn] = (rc == 1);
        row_orig[gn] = r;

        for (int ci = 0; ci < lines[r].cell_n; ci++) {
            const PdfCell *cell = &lines[r].cells[ci];
            double cmid = 0.5 * (cell->left + cell->right);
            if (cmid < x_min || cmid > x_max) continue;

            int best_c = 0;
            double best_ov = -1.0;
            for (int c = 0; c < ncols; c++) {
                double ov_l = cell->left > col_l[c] ? cell->left : col_l[c];
                double ov_r = cell->right < col_r[c] ? cell->right : col_r[c];
                double ov = ov_r - ov_l;
                if (ov > best_ov) {
                    best_ov = ov;
                    best_c = c;
                }
            }
            if (best_ov <= 0.0) {
                double best_d = 1e9;
                for (int c = 0; c < ncols; c++) {
                    double d = fabs(cmid - 0.5 * (col_l[c] + col_r[c]));
                    if (d < best_d) { best_d = d; best_c = c; }
                }
            }
            if (grid[gn][best_c].len > 0) sb_putc(&grid[gn][best_c], ' ');
            sb_puts(&grid[gn][best_c], cell->text, cell->len);
        }
        gn++;
    }
    if (gn < 2) {
        for (int r = 0; r < gn; r++) {
            for (int c = 0; c < ncols; c++) sb_free(&grid[r][c]);
            free(grid[r]);
        }
        free(grid); free(row_is_single); free(row_orig);
        return 0;
    }

    /* 3. Determine header row count (1..3 top rows before first numeric data row) */
    int hdr_rows = 1;
    int max_hdr = gn > 4 ? 4 : (gn - 1);
    int r0_num = 0;
    for (int c = 0; c < ncols; c++) {
        if (grid[0][c].len > 0 && pdf_is_numeric_cell(grid[0][c].data, grid[0][c].len)) r0_num++;
    }
    if (r0_num == 0) {
        for (int hr = 1; hr < max_hdr; hr++) {
            int num_cnt = 0, year_cnt = 0, non_empty = 0;
            for (int c = 0; c < ncols; c++) {
                if (grid[hr][c].len == 0) continue;
                non_empty++;
                if (pdf_is_year_token(grid[hr][c].data, grid[hr][c].len)) year_cnt++;
                else if (pdf_is_numeric_cell(grid[hr][c].data, grid[hr][c].len)) num_cnt++;
            }
            /* Stop immediately before any data row containing numeric values (excluding standalone year headers) */
            if (num_cnt >= 1 && year_cnt == 0) break;
            /* Single-cell section header (e.g. "Net revenue:") starts data section, not column headers */
            if (non_empty == 1 && grid[hr][0].len > 0 && grid[hr][0].data[grid[hr][0].len - 1] == ':') break;
            /* Stop if row is a single-cell prose/unit parenthetical note after a year header */
            if (non_empty == 1 && hr >= 1) {
                int prev_years = 0;
                for (int c = 0; c < ncols; c++) {
                    if (grid[hr - 1][c].len > 0 && pdf_is_year_token(grid[hr - 1][c].data, grid[hr - 1][c].len)) prev_years++;
                }
                if (prev_years >= 2) break;
            }
            hdr_rows = hr + 1;
        }
    }

    /* Build merged column headers (+ optional spanner_line above table) */
    StrBuf col_headers[PDF_MAX_COLS];
    for (int c = 0; c < ncols; c++) sb_init(&col_headers[c], 48);

    if (spanner_line && spanner_line->full_len > 0) {
        if (spanner_line->top > reg_t) reg_t = spanner_line->top;
        for (int c = 0; c < ncols; c++) {
            double cmid = 0.5 * (col_l[c] + col_r[c]);
            if (cmid >= spanner_line->left - 18.0 && cmid <= spanner_line->right + 18.0) {
                sb_puts(&col_headers[c], spanner_line->full_text, spanner_line->full_len);
            }
        }
    }
    for (int hr = 0; hr < hdr_rows; hr++) {
        for (int c = 0; c < ncols; c++) {
            if (grid[hr][c].len == 0) continue;
            if (col_headers[c].len > 0) {
                if (spanner_line && hr == 0) sb_puts(&col_headers[c], " > ", 3);
                else sb_putc(&col_headers[c], ' ');
            }
            sb_puts(&col_headers[c], grid[hr][c].data, grid[hr][c].len);
        }
    }

    /* 4. Compact data rows & stitch closely-wrapped continuation lines */
    int data_cap = gn - hdr_rows;
    int *data_idx = (int *)malloc((size_t)(data_cap > 0 ? data_cap : 1) * sizeof(int));
    int dn = 0;
    int is_drawn_grid = (rules && rules->hn >= 6 && rules->vn >= 6);

    for (int r = hdr_rows; r < gn; r++) {
        int non_empty = 0, num_cnt = 0;
        for (int c = 0; c < ncols; c++) {
            if (grid[r][c].len > 0) {
                non_empty++;
                if (pdf_is_numeric_cell(grid[r][c].data, grid[r][c].len)) num_cnt++;
            }
        }
        if (non_empty == 0) continue;

        /* Stitch wrapped text continuation line onto previous data row when vgap is tight and no numeric collision */
        int stitched = 0;
        if (dn > 0 && is_drawn_grid && (grid[r][0].len == 0 || grid[data_idx[dn - 1]][0].len == 0)) {
            int prev_r = data_idx[dn - 1];
            double y_hi = lines[row_orig[prev_r]].y_mid;
            double y_lo = lines[row_orig[r]].y_mid;
            int collides_num = 0;
            for (int c = 0; c < ncols; c++) {
                if (grid[r][c].len > 0 && grid[prev_r][c].len > 0 &&
                    (pdf_is_numeric_cell(grid[r][c].data, grid[r][c].len) ||
                     pdf_is_numeric_cell(grid[prev_r][c].data, grid[prev_r][c].len))) {
                    collides_num = 1;
                    break;
                }
            }
            if (!collides_num && y_hi >= y_lo && (y_hi - y_lo) <= fmax(vh * 3.8, 36.0)) {
                int blocked_by_hrule = 0;
                for (int c = 0; c < ncols && !blocked_by_hrule; c++) {
                    if (grid[r][c].len == 0) continue;
                    double cmid = 0.5 * (col_l[c] + col_r[c]);
                    if (pdf_has_hrule_between(rules, y_lo, y_hi, cmid)) {
                        blocked_by_hrule = 1;
                    }
                }
                if (!blocked_by_hrule) {
                    for (int c = 0; c < ncols; c++) {
                        if (grid[r][c].len == 0) continue;
                        if (grid[prev_r][c].len > 0) sb_putc(&grid[prev_r][c], ' ');
                        sb_puts(&grid[prev_r][c], grid[r][c].data, grid[r][c].len);
                    }
                    stitched = 1;
                }
            }
        }
        if (!stitched && dn > 0 && num_cnt == 0 && non_empty <= (ncols / 2 + 1) && !row_is_single[data_idx[dn - 1]]) {
            int prev_r = data_idx[dn - 1];
            double vgap = lines[row_orig[prev_r]].bottom - lines[row_orig[r]].top;
            int prev_has_data = 0, collides_with_num = 0, starts_lower_or_paren = 0;
            for (int c = 0; c < ncols; c++) {
                if (grid[prev_r][c].len > 0 && pdf_is_numeric_cell(grid[prev_r][c].data, grid[prev_r][c].len)) prev_has_data = 1;
                if (grid[r][c].len > 0) {
                    unsigned char ch0 = (unsigned char)grid[r][c].data[0];
                    if (islower(ch0) || ch0 == '(' || ch0 == '[' || ch0 == ',' || ch0 == '-' || ch0 == '/') starts_lower_or_paren = 1;
                    if (grid[prev_r][c].len > 0 && pdf_is_numeric_cell(grid[prev_r][c].data, grid[prev_r][c].len)) collides_with_num = 1;
                }
            }
            int is_section_lbl = (row_is_single[r] && grid[r][0].len > 0 && grid[r][0].data[grid[r][0].len - 1] == ':');
            if (!is_section_lbl && !collides_with_num && vgap <= fmax(vh * 0.65, 5.5) &&
                (starts_lower_or_paren || (prev_has_data && grid[r][0].len == 0))) {
                for (int c = 0; c < ncols; c++) {
                    if (grid[r][c].len == 0) continue;
                    if (grid[prev_r][c].len > 0) sb_putc(&grid[prev_r][c], ' ');
                    sb_puts(&grid[prev_r][c], grid[r][c].data, grid[r][c].len);
                }
                stitched = 1;
            }
        }
        if (!stitched) {
            data_idx[dn++] = r;
        }
    }

    /* 5. Filter out completely empty columns & check table structural quality */
    int kept_cols[PDF_MAX_COLS];
    int k_ncols = 0;
    size_t tot_cell_chars = 0;
    int tot_nonempty_cells = 0;
    for (int c = 0; c < ncols; c++) {
        int has_any = (col_headers[c].len > 0);
        if (col_headers[c].len > 0) {
            tot_cell_chars += col_headers[c].len;
            tot_nonempty_cells++;
        }
        for (int di = 0; di < dn; di++) {
            size_t cl = grid[data_idx[di]][c].len;
            if (cl > 0) {
                has_any = 1;
                tot_cell_chars += cl;
                tot_nonempty_cells++;
            }
        }
        if (has_any) kept_cols[k_ncols++] = c;
    }

    double avg_cell_len = tot_nonempty_cells > 0 ? ((double)tot_cell_chars / (double)tot_nonempty_cells) : 0.0;
    int is_diagram_scatter = (k_ncols >= 6 && avg_cell_len < 2.2);
    int min_data_rows = (k_ncols <= 2) ? 2 : 1;

    /* Reject bibliography/reference lists like "[1] | Author... Title..." */
    int is_bib_list = 0;
    if (k_ncols == 2) {
        int c0 = kept_cols[0];
        int c0_nonempty = 0, c0_bracket = 0;
        if (col_headers[c0].len >= 3 && col_headers[c0].data[0] == '[' && col_headers[c0].data[col_headers[c0].len - 1] == ']') {
            c0_nonempty++; c0_bracket++;
        } else if (col_headers[c0].len > 0) {
            c0_nonempty++;
            if (pdf_str_contains_ci(col_headers[c0].data, col_headers[c0].len, "[1]") ||
                pdf_str_contains_ci(col_headers[c0].data, col_headers[c0].len, "references")) {
                c0_bracket++;
            }
        }
        for (int di = 0; di < dn; di++) {
            const StrBuf *sb0 = &grid[data_idx[di]][c0];
            if (sb0->len == 0) continue;
            c0_nonempty++;
            if (sb0->len >= 3 && sb0->data[0] == '[' && sb0->data[sb0->len - 1] == ']') c0_bracket++;
        }
        if (c0_nonempty >= 2 && c0_bracket * 2 >= c0_nonempty) is_bib_list = 1;
    }

    /* Reject 2-column body prose mistakenly treated as a 2-column table */
    int is_two_col_prose = 0;
    if (k_ncols == 2 && dn >= 2) {
        int num_cells = 0, long_sent_cells = 0;
        for (int di = 0; di < dn; di++) {
            for (int kc = 0; kc < 2; kc++) {
                const StrBuf *s = &grid[data_idx[di]][kept_cols[kc]];
                if (s->len == 0) continue;
                if (pdf_is_numeric_cell(s->data, s->len)) num_cells++;
                if (s->len >= 42) long_sent_cells++;
            }
        }
        if (num_cells == 0 && avg_cell_len >= 42.0 && long_sent_cells >= dn) {
            is_two_col_prose = 1;
        }
    }

    /* Reject 1-row paper author/email header blocks (e.g. "Author Name | email@org.com") */
    int is_author_email_block = 0;
    if (dn == 1) {
        int email_cells = 0, ne_data = 0;
        for (int kc = 0; kc < k_ncols; kc++) {
            const StrBuf *s = &grid[data_idx[0]][kept_cols[kc]];
            if (s->len == 0) continue;
            ne_data++;
            if (memchr(s->data, '@', s->len) != NULL) email_cells++;
        }
        if (ne_data >= 2 && email_cells * 2 >= ne_data) is_author_email_block = 1;
    }

    /* Reject tiny 1..2 row inline math/prose fragments containing sqrt/element-of symbols */
    int is_inline_math = 0;
    if (dn <= 2 && k_ncols <= 4) {
        int has_math_sym = 0, has_long_prose = 0;
        for (int kc = 0; kc < k_ncols; kc++) {
            int c = kept_cols[kc];
            if (col_headers[c].len > 55) has_long_prose = 1;
            if (pdf_str_contains_ci(col_headers[c].data, col_headers[c].len, "\xE2\x88\x9A") ||
                pdf_str_contains_ci(col_headers[c].data, col_headers[c].len, "\xE2\x88\x88")) has_math_sym = 1;
            for (int di = 0; di < dn; di++) {
                const StrBuf *s = &grid[data_idx[di]][c];
                if (s->len > 55) has_long_prose = 1;
                if (pdf_str_contains_ci(s->data, s->len, "\xE2\x88\x9A") ||
                    pdf_str_contains_ci(s->data, s->len, "\xE2\x88\x88")) has_math_sym = 1;
            }
        }
        if (has_math_sym && has_long_prose) is_inline_math = 1;
    }

    int ok = 0;
    if (!is_diagram_scatter && !is_bib_list && !is_two_col_prose && !is_author_email_block && !is_inline_math && k_ncols >= 2 && dn >= min_data_rows) {
        /* Emit GitHub-Flavored Markdown pipe table */
        if (md->len > 0) sb_puts(md, "\n\n", 2);
        sb_puts(md, "| ", 2);
        for (int kc = 0; kc < k_ncols; kc++) {
            int c = kept_cols[kc];
            pdf_append_escaped_cell(md, col_headers[c].data, col_headers[c].len);
            sb_puts(md, kc + 1 < k_ncols ? " | " : " |", kc + 1 < k_ncols ? 3 : 2);
        }
        sb_putc(md, '\n');
        sb_puts(md, "|", 1);
        for (int kc = 0; kc < k_ncols; kc++) sb_puts(md, "---|", 4);
        sb_putc(md, '\n');

        for (int di = 0; di < dn; di++) {
            int r = data_idx[di];
            sb_puts(md, "| ", 2);
            for (int kc = 0; kc < k_ncols; kc++) {
                int c = kept_cols[kc];
                pdf_append_escaped_cell(md, grid[r][c].data, grid[r][c].len);
                sb_puts(md, kc + 1 < k_ncols ? " | " : " |", kc + 1 < k_ncols ? 3 : 2);
            }
            sb_putc(md, '\n');
        }

        /* Save structured table into table_vec */
        if (table_vec) {
            PdfTableOut *to = pdf_table_vec_push(table_vec);
            to->ncols = k_ncols;
            to->nrows = dn;
            to->cols = (char **)calloc((size_t)k_ncols, sizeof(char *));
            for (int kc = 0; kc < k_ncols; kc++) {
                int c = kept_cols[kc];
                to->cols[kc] = pdf_strdup_len(col_headers[c].data, col_headers[c].len);
            }
            to->rows = (char ***)calloc((size_t)dn, sizeof(char **));
            for (int di = 0; di < dn; di++) {
                int r = data_idx[di];
                to->rows[di] = (char **)calloc((size_t)k_ncols, sizeof(char *));
                for (int kc = 0; kc < k_ncols; kc++) {
                    int c = kept_cols[kc];
                    to->rows[di][kc] = pdf_strdup_len(grid[r][c].data, grid[r][c].len);
                }
            }
            to->bbox[0] = reg_l;
            to->bbox[1] = reg_b;
            to->bbox[2] = reg_r;
            to->bbox[3] = reg_t;
        }
        (*table_count)++;
        ok = 1;
    }

    for (int c = 0; c < ncols; c++) sb_free(&col_headers[c]);
    for (int r = 0; r < gn; r++) {
        for (int c = 0; c < ncols; c++) sb_free(&grid[r][c]);
        free(grid[r]);
    }
    free(grid);
    free(row_is_single);
    free(row_orig);
    free(data_idx);
    return ok;
}

static int pdf_emit_table_or_side_by_side(
    const PdfLine *lines,
    int r_start,
    int r_end,
    double body_h,
    const PdfRules *rules,
    const PdfLine *spanner_line,
    StrBuf *md,
    PdfTableVec *table_vec,
    int *table_count
) {
    /* Check for a persistent wide vertical whitespace gutter separating side-by-side tables */
    int total_cells = 0;
    double sum_vh = 0.0;
    int vh_n = 0;
    for (int r = r_start; r < r_end; r++) {
        total_cells += lines[r].cell_n;
        sum_vh += lines[r].box_h;
        vh_n++;
    }
    double vh = vh_n > 0 ? (sum_vh / (double)vh_n) : body_h;
    if (vh < 5.0) vh = 5.0;

    if (total_cells >= 12) {
        PdfInterval *ivs = (PdfInterval *)malloc((size_t)total_cells * sizeof(PdfInterval));
        int iv_n = 0;
        for (int r = r_start; r < r_end; r++) {
            if (lines[r].cell_n < 2) continue;
            for (int ci = 0; ci < lines[r].cell_n; ci++) {
                ivs[iv_n].l = lines[r].cells[ci].left;
                ivs[iv_n].r = lines[r].cells[ci].right;
                iv_n++;
            }
        }
        if (iv_n >= 12) {
            qsort(ivs, (size_t)iv_n, sizeof(PdfInterval), pdf_cmp_interval);
            double best_gap = 0.0;
            double split_x = 0.0;
            double cur_r = ivs[0].r;
            double min_gutter = fmax(vh * 1.8, 17.5);
            for (int k = 1; k < iv_n; k++) {
                double g = ivs[k].l - cur_r;
                if (g >= min_gutter && g > best_gap) {
                    double sx = 0.5 * (cur_r + ivs[k].l);
                    int l_multi = 0, r_multi = 0;
                    int l_only = 0, r_only = 0;
                    int r_first_tot = 0, r_first_txt = 0;
                    for (int r = r_start; r < r_end; r++) {
                        int lc = 0, rc = 0;
                        const PdfCell *r_first = NULL;
                        for (int ci = 0; ci < lines[r].cell_n; ci++) {
                            double cm = 0.5 * (lines[r].cells[ci].left + lines[r].cells[ci].right);
                            if (cm < sx) lc++;
                            else {
                                if (!r_first) r_first = &lines[r].cells[ci];
                                rc++;
                            }
                        }
                        if (lc >= 2) l_multi++;
                        if (rc >= 2) r_multi++;
                        if (lc >= 2 && rc == 0) l_only++;
                        if (rc >= 2 && lc == 0) r_only++;
                        if (r_first && r_first->len > 0) {
                            r_first_tot++;
                            if (!pdf_is_numeric_cell(r_first->text, r_first->len) &&
                                !pdf_is_year_token(r_first->text, r_first->len)) {
                                r_first_txt++;
                            }
                        }
                    }
                    int desync = (l_only >= 2 && r_only >= 2);
                    int wide_independent = (g >= fmax(vh * 3.0, 28.0) && r_first_tot >= 3 && r_first_txt * 2 >= r_first_tot);
                    if (l_multi >= 3 && r_multi >= 3 && (desync || wide_independent)) {
                        best_gap = g;
                        split_x = sx;
                    }
                }
                if (ivs[k].r > cur_r) cur_r = ivs[k].r;
            }
            free(ivs);
            if (best_gap >= min_gutter) {
                int ok_l = pdf_emit_table_region(lines, r_start, r_end, -1e9, split_x, body_h, rules, NULL, md, table_vec, table_count);
                int ok_r = pdf_emit_table_region(lines, r_start, r_end, split_x, 1e9, body_h, rules, NULL, md, table_vec, table_count);
                if (ok_l || ok_r) return 1;
            }
        } else {
            free(ivs);
        }
    }
    return pdf_emit_table_region(lines, r_start, r_end, -1e9, 1e9, body_h, rules, spanner_line, md, table_vec, table_count);
}

static void pdf_emit_band_markdown(
    PdfSpan **spans,
    int span_n,
    double body_h,
    double page_w,
    int allow_tables,
    const PdfRules *rules,
    StrBuf *md,
    char **headings,
    int *heading_n,
    int max_headings,
    PdfTableVec *table_vec,
    int *table_count
) {
    if (span_n <= 0) return;
    PdfLine *lines = NULL;
    int line_n = 0;
    pdf_build_lines(spans, span_n, rules, &lines, &line_n);
    if (line_n <= 0) return;

    double grid_b = 1e9, grid_t = -1e9;
    int has_drawn_grid = (rules && rules->vn >= 6 && rules->hn >= 6);
    if (has_drawn_grid) {
        for (int vi = 0; vi < rules->vn; vi++) {
            if (rules->v[vi].bottom < grid_b) grid_b = rules->v[vi].bottom;
            if (rules->v[vi].top > grid_t) grid_t = rules->v[vi].top;
        }
    }

    int prev_was_para = 0;
    int prev_soft_hyph = 0;
    double prev_bottom = 0.0;
    double prev_h = body_h;
    double prev_left = 0.0;

    int i = 0;
    while (i < line_n) {
        /* Look ahead for a 1-cell spanner header line sitting right above a multi-cell table (e.g. "Year Ended December 31,") */
        const PdfLine *spanner_line = NULL;
        int tbl_start = i;
        if (allow_tables && lines[i].cell_n == 1 && i + 1 < line_n && lines[i + 1].cell_n >= 2 &&
            lines[i].full_len > 0 && lines[i].full_len <= 64 &&
            lines[i].full_text[lines[i].full_len - 1] != '.' &&
            !pdf_looks_like_math_line(lines[i].full_text, lines[i].full_len)) {
            double vgap_sp = lines[i].bottom - lines[i + 1].top;
            if (vgap_sp >= -2.0 && vgap_sp <= fmax(body_h * 1.6, 15.0) &&
                lines[i].left >= lines[i + 1].left - 24.0 &&
                lines[i].right <= lines[i + 1].right + 24.0) {
                spanner_line = &lines[i];
                tbl_start = i + 1;
            }
        }

        /* Detect consecutive multi-cell table runs (supports up to 24 cols, section rows, stacked splits) */
        if (allow_tables && tbl_start < line_n && lines[tbl_start].cell_n >= 2) {
            int j = tbl_start;
            int multi_rows = 0;
            int math_rows = 0;
            int num_rows = 0;
            int prev_was_total = 0;
            int in_drawn_grid = (has_drawn_grid && lines[tbl_start].y_mid >= grid_b - 5.0 && lines[tbl_start].y_mid <= grid_t + 5.0);
            double vgap_limit = in_drawn_grid ? fmax(body_h * 3.8, 38.0) : fmax(body_h * 1.85, 16.0);

            while (j < line_n) {
                double vgap = (j > tbl_start) ? (lines[j - 1].bottom - lines[j].top) : 0.0;
                if (j > tbl_start && vgap > vgap_limit) break;

                int vrules_at_j = 0;
                if (in_drawn_grid) {
                    for (int vi = 0; vi < rules->vn; vi++) {
                        if (lines[j].y_mid >= rules->v[vi].bottom - 3.0 && lines[j].y_mid <= rules->v[vi].top + 3.0) {
                            vrules_at_j++;
                        }
                    }
                    /* If a gap has no vertical border enclosing the next line and exceeds standard line gap, stop */
                    if (j > tbl_start && vrules_at_j < 2 && vgap > fmax(body_h * 1.85, 16.0)) break;
                }

                if (lines[j].cell_n >= 2) {
                    int r_has_num = 0;
                    for (int ci = 0; ci < lines[j].cell_n; ci++) {
                        if (pdf_is_numeric_cell(lines[j].cells[ci].text, lines[j].cells[ci].len)) { r_has_num = 1; break; }
                    }
                    /* Stacked-table split: break when a new pure-text header row appears after a Total row or after a gap */
                    if (num_rows >= 2 && !r_has_num && (prev_was_total || vgap > fmax(body_h * 1.05, 9.5))) {
                        break;
                    }
                    multi_rows++;
                    if (pdf_looks_like_math_line(lines[j].full_text, lines[j].full_len)) math_rows++;
                    if (r_has_num) num_rows++;
                    prev_was_total = (lines[j].cells[0].len >= 5 &&
                                      (ascii_strncasecmp(lines[j].cells[0].text, "total", 5) == 0 ||
                                       ascii_strncasecmp(lines[j].cells[0].text, "subtotal", 8) == 0));
                    j++;
                } else if (lines[j].cell_n == 1 && lines[j].full_len > 0 && lines[j].full_len < 72) {
                    /* Inside an explicitly bordered drawn grid (e.g. timetable cells), keep single-cell rows enclosed by vertical borders */
                    if (in_drawn_grid && vrules_at_j >= 2 &&
                        !(num_rows >= 2 && vgap > fmax(body_h * 1.25, 11.0) && lines[j].full_len > 24)) {
                        prev_was_total = 0;
                        j++;
                        continue;
                    }
                    /* Look ahead up to 3 consecutive short single-cell unit/section lines before a multi-cell row */
                    int look = j + 1;
                    while (look < line_n && look - j < 3 && lines[look].cell_n == 1 &&
                           lines[look].full_len > 0 && lines[look].full_len < 72 &&
                           (lines[look - 1].bottom - lines[look].top) <= vgap_limit) {
                        look++;
                    }
                    if (look >= line_n || lines[look].cell_n < 2) break;
                    if ((lines[look - 1].bottom - lines[look].top) > vgap_limit) break;
                    /* Break before a standalone caption/title of a NEXT stacked table (after data rows) */
                    if (num_rows >= 2 && (prev_was_total || vgap > fmax(body_h * 1.25, 11.0)) &&
                        lines[j].full_text[lines[j].full_len - 1] != ':') {
                        break;
                    }
                    prev_was_total = 0;
                    j++;
                } else {
                    break;
                }
            }

            int run_len = j - tbl_start;
            int is_math_block = (math_rows >= 2) || (math_rows >= 1 && run_len <= 4);

            int local_h = 0, local_v = 0;
            if (rules && run_len > 0) {
                double r_bot = lines[j - 1].bottom - 12.0;
                double r_top = lines[tbl_start].top + 12.0;
                for (int hi = 0; hi < rules->hn; hi++) {
                    if (rules->h[hi].y >= r_bot && rules->h[hi].y <= r_top) {
                        local_h++;
                        if (local_h >= 2) break;
                    }
                }
                for (int vi = 0; vi < rules->vn; vi++) {
                    if (rules->v[vi].top >= r_bot && rules->v[vi].bottom <= r_top) {
                        local_v++;
                        if (local_v >= 2) break;
                    }
                }
            }
            int has_local_rules = (local_h >= 2 || local_v >= 2);

            /* Guard against justified prose mistakenly splitting into a 2-cell run */
            int looks_like_justified_prose = 0;
            if (num_rows == 0 && !has_local_rules) {
                int wide_2cell = 0;
                for (int r = tbl_start; r < j; r++) {
                    if (lines[r].cell_n == 2 && (lines[r].right - lines[r].left) > page_w * 0.65 &&
                        (lines[r].cells[1].left - lines[r].cells[0].right) < fmax(body_h * 1.2, 11.0)) {
                        wide_2cell++;
                    }
                }
                if (wide_2cell * 2 >= run_len) looks_like_justified_prose = 1;
            }

            int min_multi = has_local_rules ? 2 : 3;
            int passes_density = in_drawn_grid ? (multi_rows >= 2 && run_len >= 3) : (multi_rows >= min_multi && (double)multi_rows / (double)run_len >= 0.50);
            if (!is_math_block && !looks_like_justified_prose && passes_density) {
                if (pdf_emit_table_or_side_by_side(lines, tbl_start, j, body_h, rules, spanner_line, md, table_vec, table_count)) {
                    prev_was_para = 0;
                    prev_soft_hyph = 0;
                    prev_bottom = lines[j - 1].bottom;
                    prev_h = lines[j - 1].eff_h;
                    prev_left = lines[j - 1].left;
                    i = j;
                    continue;
                }
            }
        }

        PdfLine *ln = &lines[i];
        if (ln->full_len == 0) { i++; continue; }

        double ratio = body_h > 1.0 ? (ln->eff_h / body_h) : 1.0;
        int is_mostly_bold = (ln->total_chars > 0 && ((double)ln->bold_chars / (double)ln->total_chars) >= 0.65);
        int is_bullet = pdf_is_bullet_line(ln->full_text, ln->full_len);

        int h_level = 0;
        if (!is_bullet && ln->full_len <= 145) {
            int ends_sentence = (ln->full_text[ln->full_len - 1] == '.' || ln->full_text[ln->full_len - 1] == ',' || ln->full_text[ln->full_len - 1] == ';');
            if (ratio >= 1.32 && (!ends_sentence || (ratio >= 1.50 && ln->full_len <= 60))) {
                h_level = 1;
            } else if (ratio >= 1.14 && !ends_sentence && ln->full_len <= 110) {
                h_level = 2;
            } else if (is_mostly_bold && ln->full_len <= 85 && !ends_sentence &&
                       (ratio >= 1.04 || pdf_looks_like_numbered_heading(ln->full_text, ln->full_len) ||
                        ascii_strncasecmp(ln->full_text, "abstract", 8) == 0 ||
                        ascii_strncasecmp(ln->full_text, "references", 10) == 0 ||
                        ascii_strncasecmp(ln->full_text, "conclusion", 10) == 0 ||
                        ascii_strncasecmp(ln->full_text, "introduction", 12) == 0)) {
                h_level = 3;
            }
        }

        if (h_level > 0) {
            StrBuf htxt;
            sb_init(&htxt, ln->full_len + 64);
            sb_puts(&htxt, ln->full_text, ln->full_len);
            while (i + 1 < line_n && h_level <= 2) {
                PdfLine *nx = &lines[i + 1];
                double vgap = ln->bottom - nx->top;
                double nx_ratio = body_h > 1.0 ? (nx->eff_h / body_h) : 1.0;
                if (fabs(nx_ratio - ratio) < 0.08 && vgap >= -2.0 && vgap <= ln->eff_h * 1.15 &&
                    nx->full_len > 0 && htxt.len + nx->full_len < 160) {
                    sb_putc(&htxt, ' ');
                    sb_puts(&htxt, nx->full_text, nx->full_len);
                    ln = nx;
                    i++;
                } else {
                    break;
                }
            }
            if (md->len > 0) sb_puts(md, "\n\n", 2);
            for (int h = 0; h < h_level; h++) sb_putc(md, '#');
            sb_putc(md, ' ');
            sb_puts(md, htxt.data, htxt.len);
            if (*heading_n < max_headings) {
                headings[*heading_n] = pdf_strdup_len(htxt.data, htxt.len);
                if (headings[*heading_n]) (*heading_n)++;
            }
            sb_free(&htxt);
            prev_was_para = 0;
            prev_soft_hyph = 0;
            prev_bottom = ln->bottom;
            prev_h = ln->eff_h;
            prev_left = ln->left;
            i++;
            continue;
        }

        if (is_bullet) {
            if (md->len > 0) sb_puts(md, prev_was_para ? "\n\n" : "\n", prev_was_para ? 2 : 1);
            size_t skip = 0;
            if ((unsigned char)ln->full_text[0] == 0xE2) {
                skip = 3;
                while (skip < ln->full_len && ln->full_text[skip] == ' ') skip++;
                sb_puts(md, "- ", 2);
                sb_puts(md, ln->full_text + skip, ln->full_len - skip);
            } else {
                sb_puts(md, ln->full_text, ln->full_len);
            }
            prev_was_para = 1;
            prev_soft_hyph = ln->ends_soft_hyphen;
            prev_bottom = ln->bottom;
            prev_h = ln->eff_h;
            prev_left = ln->left;
            i++;
            continue;
        }

        /* Normal body prose line: decide paragraph break vs wrapped continuation */
        int new_para = !prev_was_para;
        if (prev_was_para) {
            double vgap = prev_bottom - ln->top;
            double line_thresh = fmax(fmax(prev_h, ln->eff_h) * 0.85, 7.5);
            if (vgap > line_thresh) new_para = 1;
            if (!new_para && (ln->left - prev_left) > fmax(body_h * 0.9, 8.0) &&
                md->len > 0 && (md->data[md->len - 1] == '.' || md->data[md->len - 1] == '?' || md->data[md->len - 1] == '!')) {
                new_para = 1;
            }
        }

        if (new_para) {
            if (md->len > 0) sb_puts(md, "\n\n", 2);
            sb_puts(md, ln->full_text, ln->full_len);
        } else if (prev_soft_hyph && ln->full_len > 0 && islower((unsigned char)ln->full_text[0])) {
            sb_putc(md, '-');
            if (!pdf_is_keep_hyphen_prefix(md->data, md->len)) {
                md->len--;
                md->data[md->len] = '\0';
            }
            sb_puts(md, ln->full_text, ln->full_len);
        } else if (md->len >= 2 && md->data[md->len - 1] == '-' && isalpha((unsigned char)md->data[md->len - 2]) &&
                   ln->full_len > 0 && islower((unsigned char)ln->full_text[0]) &&
                   !pdf_is_keep_hyphen_prefix(md->data, md->len)) {
            md->len--;
            md->data[md->len] = '\0';
            sb_puts(md, ln->full_text, ln->full_len);
        } else {
            if (md->len > 0 && md->data[md->len - 1] != ' ' && md->data[md->len - 1] != '\n') {
                sb_putc(md, ' ');
            }
            sb_puts(md, ln->full_text, ln->full_len);
        }

        prev_was_para = 1;
        prev_soft_hyph = ln->ends_soft_hyphen;
        prev_bottom = ln->bottom;
        prev_h = ln->eff_h;
        prev_left = ln->left;
        i++;
    }

    pdf_free_lines(lines, line_n);
}

static void pdf_structure_spans_native(
    PdfSpan *spans,
    int span_n,
    double page_w,
    double page_h,
    double *io_body_h,
    PdfHRule *h_arr,
    int h_cnt,
    PdfVRule *v_arr,
    int v_cnt,
    StrBuf *md,
    char **headings,
    int *heading_n,
    int max_headings,
    PdfTableVec *table_vec,
    int *out_table_count,
    int *out_two_column
) {
    (void)page_h;
    if (h_arr && h_cnt > 1) qsort(h_arr, (size_t)h_cnt, sizeof(PdfHRule), pdf_cmp_hrule_y);
    if (v_arr && v_cnt > 1) qsort(v_arr, (size_t)v_cnt, sizeof(PdfVRule), pdf_cmp_vrule_x);
    PdfRules rules = { h_arr, h_cnt, v_arr, v_cnt };

    double body_h = *io_body_h;
    int two_column = 0;

    if (span_n > 0) {
        /* 1. Determine body font height (median across non-trivial spans) */
        if (body_h <= 2.0) {
            double *hs = (double *)malloc((size_t)span_n * sizeof(double));
            int hn = 0;
            for (int i = 0; i < span_n; i++) {
                if (spans[i].len >= 4) hs[hn++] = spans[i].eff_h;
            }
            if (hn == 0) {
                for (int i = 0; i < span_n; i++) hs[hn++] = spans[i].eff_h;
            }
            qsort(hs, (size_t)hn, sizeof(double), pdf_cmp_double);
            body_h = hs[hn / 2];
            free(hs);
            if (body_h < 5.0) body_h = 10.0;
        }

        /* 2. Detect 2-column page layout via prose-width gutter search (skip on drawn-grid tabular pages) */
        double best_gutter = page_w * 0.5;
        int best_min_side = 0;
        if (rules.vn < 4 && rules.hn < 4) {
            int fw_prose = 0;
            for (int i = 0; i < span_n; i++) {
                double sw = spans[i].right - spans[i].left;
                if (sw > page_w * 0.52 && spans[i].len >= 32) fw_prose++;
            }
            for (int step = 0; step <= 6; step++) {
                double gx = page_w * (0.44 + 0.02 * (double)step);
                int l_prose = 0, r_prose = 0, cross_prose = 0;
                for (int i = 0; i < span_n; i++) {
                    double sw = spans[i].right - spans[i].left;
                    if (sw > page_w * 0.52) continue;
                    if (sw < page_w * 0.22 || spans[i].len < 20) continue;
                    if (spans[i].right <= gx + 4.0) l_prose++;
                    else if (spans[i].left >= gx - 4.0) r_prose++;
                    else cross_prose++;
                }
                int ms = l_prose < r_prose ? l_prose : r_prose;
                if (ms >= 6 && (l_prose + r_prose) > cross_prose * 3 &&
                    (l_prose + r_prose) >= fw_prose * 2 && ms > best_min_side) {
                    best_min_side = ms;
                    best_gutter = gx;
                    two_column = 1;
                }
            }
        }

        if (!two_column) {
            PdfSpan **ptrs = (PdfSpan **)malloc((size_t)span_n * sizeof(PdfSpan *));
            for (int i = 0; i < span_n; i++) ptrs[i] = &spans[i];
            pdf_emit_band_markdown(ptrs, span_n, body_h, page_w, 1, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
            free(ptrs);
        } else {
            PdfSpan **all_p = (PdfSpan **)malloc((size_t)span_n * sizeof(PdfSpan *));
            for (int i = 0; i < span_n; i++) all_p[i] = &spans[i];
            qsort(all_p, (size_t)span_n, sizeof(PdfSpan *), pdf_cmp_span_y);

            PdfSpan **fw_buf = (PdfSpan **)malloc((size_t)span_n * sizeof(PdfSpan *));
            PdfSpan **l_buf = (PdfSpan **)malloc((size_t)span_n * sizeof(PdfSpan *));
            PdfSpan **r_buf = (PdfSpan **)malloc((size_t)span_n * sizeof(PdfSpan *));
            int fw_n = 0, l_n = 0, r_n = 0;

            for (int i = 0; i < span_n; i++) {
                PdfSpan *sp = all_p[i];
                double sw = sp->right - sp->left;
                int crosses = (sp->left < best_gutter - 6.0 && sp->right > best_gutter + 6.0);
                int is_fw = (sw > page_w * 0.50) || (crosses && sw > page_w * 0.25);

                if (is_fw) {
                    if (l_n > 0 || r_n > 0) {
                        if (l_n > 0) {
                            pdf_emit_band_markdown(l_buf, l_n, body_h, page_w * 0.5, 0, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
                            l_n = 0;
                        }
                        if (r_n > 0) {
                            pdf_emit_band_markdown(r_buf, r_n, body_h, page_w * 0.5, 0, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
                            r_n = 0;
                        }
                    }
                    fw_buf[fw_n++] = sp;
                } else {
                    if (fw_n > 0) {
                        pdf_emit_band_markdown(fw_buf, fw_n, body_h, page_w, 1, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
                        fw_n = 0;
                    }
                    double cx = 0.5 * (sp->left + sp->right);
                    if (cx < best_gutter) l_buf[l_n++] = sp;
                    else r_buf[r_n++] = sp;
                }
            }
            if (fw_n > 0) pdf_emit_band_markdown(fw_buf, fw_n, body_h, page_w, 1, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
            if (l_n > 0) pdf_emit_band_markdown(l_buf, l_n, body_h, page_w * 0.5, 0, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);
            if (r_n > 0) pdf_emit_band_markdown(r_buf, r_n, body_h, page_w * 0.5, 0, &rules, md, headings, heading_n, max_headings, table_vec, out_table_count);

            free(fw_buf);
            free(l_buf);
            free(r_buf);
            free(all_p);
        }
    }
    *io_body_h = body_h;
    *out_two_column = two_column;
}

static PyObject *pdf_tables_to_pylist(const PdfTableVec *table_vec, int include_page) {
    PyObject *o_tables = PyList_New((Py_ssize_t)table_vec->count);
    for (int ti = 0; ti < table_vec->count; ti++) {
        const PdfTableOut *t = &table_vec->items[ti];
        PyObject *td = PyDict_New();
        PyObject *o_cols = PyList_New((Py_ssize_t)t->ncols);
        PyObject *col_keys[PDF_MAX_COLS];
        char col_key_strs[PDF_MAX_COLS][176];
        for (int c = 0; c < t->ncols; c++) {
            const char *cn = t->cols[c] ? t->cols[c] : "";
            PyObject *s_col = utf8_text(cn);
            PyList_SetItem(o_cols, (Py_ssize_t)c, s_col);
            /* Build clean non-empty unique dict keys for JSON records */
            char keybuf[160];
            if (cn[0] == '\0') {
                snprintf(keybuf, sizeof(keybuf), "Column %d", c + 1);
            } else {
                snprintf(keybuf, sizeof(keybuf), "%.140s", cn);
            }
            /* Deduplicate identical column headers */
            int dup = 0;
            for (int pc = 0; pc < c; pc++) {
                if (strcmp(col_key_strs[pc], keybuf) == 0) dup++;
            }
            if (dup > 0) {
                snprintf(col_key_strs[c], sizeof(col_key_strs[c]), "%.140s (%d)", keybuf, dup + 1);
            } else {
                snprintf(col_key_strs[c], sizeof(col_key_strs[c]), "%s", keybuf);
            }
            col_keys[c] = utf8_text(col_key_strs[c]);
        }
        PyObject *o_rows = PyList_New((Py_ssize_t)t->nrows);
        PyObject *o_recs = PyList_New((Py_ssize_t)t->nrows);
        for (int r = 0; r < t->nrows; r++) {
            PyObject *rl = PyList_New((Py_ssize_t)t->ncols);
            PyObject *rd = PyDict_New();
            for (int c = 0; c < t->ncols; c++) {
                const char *val = t->rows[r][c] ? t->rows[r][c] : "";
                PyObject *o_val = utf8_text(val);
                PyList_SetItem(rl, (Py_ssize_t)c, o_val);
                PyDict_SetItem(rd, col_keys[c], o_val);
            }
            PyList_SetItem(o_rows, (Py_ssize_t)r, rl);
            PyList_SetItem(o_recs, (Py_ssize_t)r, rd);
        }
        for (int c = 0; c < t->ncols; c++) Py_DECREF(col_keys[c]);

        PyObject *o_bbox = PyList_New(4);
        for (int bi = 0; bi < 4; bi++) {
            PyList_SetItem(o_bbox, (Py_ssize_t)bi, PyFloat_FromDouble(floor(t->bbox[bi] * 10.0 + 0.5) / 10.0));
        }
        PyObject *o_rc = PyLong_FromLong(t->nrows);
        PyObject *o_cc = PyLong_FromLong(t->ncols);
        if (include_page) {
            PyObject *o_pg = PyLong_FromLong(t->page > 0 ? t->page : 1);
            PyDict_SetItemString(td, "page", o_pg); Py_DECREF(o_pg);
        }
        PyDict_SetItemString(td, "columns", o_cols); Py_DECREF(o_cols);
        PyDict_SetItemString(td, "rows", o_rows); Py_DECREF(o_rows);
        PyDict_SetItemString(td, "records", o_recs); Py_DECREF(o_recs);
        PyDict_SetItemString(td, "row_count", o_rc); Py_DECREF(o_rc);
        PyDict_SetItemString(td, "col_count", o_cc); Py_DECREF(o_cc);
        PyDict_SetItemString(td, "bbox", o_bbox); Py_DECREF(o_bbox);
        PyList_SetItem(o_tables, (Py_ssize_t)ti, td);
    }
    return o_tables;
}

static PyObject *py_structure_pdf_page(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *spans_list = NULL;
    double page_w = 612.0;
    double page_h = 792.0;
    double body_font_in = 0.0;
    PyObject *h_rules_obj = NULL;
    PyObject *v_rules_obj = NULL;
    if (!PyArg_ParseTuple(args, "Odd|dOO", &spans_list, &page_w, &page_h, &body_font_in, &h_rules_obj, &v_rules_obj)) {
        return NULL;
    }
    if (!PyList_Check(spans_list)) {
        PyErr_SetString(PyExc_TypeError, "spans must be a list of 7-tuples");
        return NULL;
    }
    if (page_w < 50.0) page_w = 612.0;
    if (page_h < 50.0) page_h = 792.0;

    Py_ssize_t raw_n = PyList_Size(spans_list);
    PdfSpan *spans = (PdfSpan *)calloc((size_t)(raw_n > 0 ? raw_n : 1), sizeof(PdfSpan));
    int span_n = 0;

    for (Py_ssize_t i = 0; i < raw_n; i++) {
        PyObject *tup = PyList_GetItem(spans_list, i);
        if (!tup || !PyTuple_Check(tup) || PyTuple_Size(tup) < 7) continue;
        double l = PyFloat_AsDouble(PyTuple_GetItem(tup, 0));
        double b = PyFloat_AsDouble(PyTuple_GetItem(tup, 1));
        double r = PyFloat_AsDouble(PyTuple_GetItem(tup, 2));
        double t = PyFloat_AsDouble(PyTuple_GetItem(tup, 3));
        double fs = PyFloat_AsDouble(PyTuple_GetItem(tup, 4));
        long fw = PyLong_AsLong(PyTuple_GetItem(tup, 5));
        PyObject *txt_obj = PyTuple_GetItem(tup, 6);
        if (PyErr_Occurred()) { PyErr_Clear(); continue; }
        if (!txt_obj || !PyUnicode_Check(txt_obj)) continue;
        Py_ssize_t slen = 0;
        const char *s = PyUnicode_AsUTF8AndSize(txt_obj, &slen);
        if (!s || slen <= 0) continue;

        double w = r - l;
        double h = t - b;
        if (w < 0.0) { double tmp = l; l = r; r = tmp; w = -w; }
        if (h < 0.0) { double tmp = b; b = t; t = tmp; h = -h; }
        /* Drop rotated vertical sidebar watermarks (tall skinny boxes with >= 6 chars) */
        if (h > w * 2.2 && slen >= 6 && h > 40.0) continue;

        char *clean = NULL;
        size_t clen = 0;
        int soft_hyph = 0;
        pdf_normalize_span_text(s, (size_t)slen, &clean, &clen, &soft_hyph);
        if (clen == 0) { free(clean); continue; }

        /* Drop extreme top/bottom margin page numbers */
        if ((b < page_h * 0.055 || t > page_h * 0.945) && pdf_is_margin_page_number(clean, clen)) {
            free(clean);
            continue;
        }

        double eff_h = (fs > 2.5 && fs < 80.0) ? fs : h;
        if (eff_h < 4.0) eff_h = 4.0;
        if (eff_h > 72.0) eff_h = 72.0;
        double box_h = (h >= 3.5 && h <= 72.0) ? h : eff_h;

        PdfSpan *sp = &spans[span_n++];
        sp->left = l;
        sp->bottom = b;
        sp->right = r;
        sp->top = t;
        sp->eff_h = eff_h;
        sp->box_h = box_h;
        sp->weight = (int)fw;
        sp->soft_hyphen = soft_hyph;
        sp->text = clean;
        sp->len = clen;
    }

    /* Parse optional horizontal & vertical vector rules (no arbitrary 500-rule cap) */
    PdfHRule *h_arr = NULL;
    int h_cnt = 0;
    if (h_rules_obj && PyList_Check(h_rules_obj)) {
        Py_ssize_t hn = PyList_Size(h_rules_obj);
        if (hn > 0) {
            h_arr = (PdfHRule *)malloc((size_t)hn * sizeof(PdfHRule));
            for (Py_ssize_t i = 0; i < hn; i++) {
                PyObject *it = PyList_GetItem(h_rules_obj, i);
                if (!it || !PyTuple_Check(it) || PyTuple_Size(it) < 3) continue;
                double rl = PyFloat_AsDouble(PyTuple_GetItem(it, 0));
                double ry = PyFloat_AsDouble(PyTuple_GetItem(it, 1));
                double rr = PyFloat_AsDouble(PyTuple_GetItem(it, 2));
                if (PyErr_Occurred()) { PyErr_Clear(); continue; }
                h_arr[h_cnt].left = rl < rr ? rl : rr;
                h_arr[h_cnt].y = ry;
                h_arr[h_cnt].right = rl < rr ? rr : rl;
                h_cnt++;
            }
        }
    }
    PdfVRule *v_arr = NULL;
    int v_cnt = 0;
    if (v_rules_obj && PyList_Check(v_rules_obj)) {
        Py_ssize_t vn = PyList_Size(v_rules_obj);
        if (vn > 0) {
            v_arr = (PdfVRule *)malloc((size_t)vn * sizeof(PdfVRule));
            for (Py_ssize_t i = 0; i < vn; i++) {
                PyObject *it = PyList_GetItem(v_rules_obj, i);
                if (!it || !PyTuple_Check(it) || PyTuple_Size(it) < 3) continue;
                double rx = PyFloat_AsDouble(PyTuple_GetItem(it, 0));
                double rb = PyFloat_AsDouble(PyTuple_GetItem(it, 1));
                double rt = PyFloat_AsDouble(PyTuple_GetItem(it, 2));
                if (PyErr_Occurred()) { PyErr_Clear(); continue; }
                v_arr[v_cnt].x = rx;
                v_arr[v_cnt].bottom = rb < rt ? rb : rt;
                v_arr[v_cnt].top = rb < rt ? rt : rb;
                v_cnt++;
            }
        }
    }

    StrBuf md;
    sb_init(&md, 4096);
    char *headings[32];
    int heading_n = 0;
    int table_count = 0;
    int two_column = 0;
    double body_h = body_font_in;
    PdfTableVec table_vec;
    pdf_table_vec_init(&table_vec);

    Py_BEGIN_ALLOW_THREADS
    pdf_structure_spans_native(
        spans, span_n, page_w, page_h, &body_h,
        h_arr, h_cnt, v_arr, v_cnt,
        &md, headings, &heading_n, 32, &table_vec, &table_count, &two_column
    );
    Py_END_ALLOW_THREADS

    free(h_arr);
    free(v_arr);
    for (int i = 0; i < span_n; i++) free(spans[i].text);
    free(spans);

    PyObject *res = PyDict_New();
    PyObject *o_md = PyUnicode_DecodeUTF8(md.data ? md.data : "", (Py_ssize_t)md.len, "replace");
    PyObject *o_heads = PyList_New((Py_ssize_t)heading_n);
    for (int i = 0; i < heading_n; i++) {
        PyList_SetItem(o_heads, (Py_ssize_t)i, utf8_text(headings[i]));
        free(headings[i]);
    }
    PyObject *o_tables = pdf_tables_to_pylist(&table_vec, 0);
    pdf_table_vec_free(&table_vec);

    PyObject *o_tc = PyLong_FromLong(table_count);
    PyObject *o_bh = PyFloat_FromDouble(floor(body_h * 10.0 + 0.5) / 10.0);
    PyObject *o_2c = PyBool_FromLong(two_column);
    PyDict_SetItemString(res, "markdown", o_md); Py_DECREF(o_md);
    PyDict_SetItemString(res, "headings", o_heads); Py_DECREF(o_heads);
    PyDict_SetItemString(res, "tables", o_tables); Py_DECREF(o_tables);
    PyDict_SetItemString(res, "table_count", o_tc); Py_DECREF(o_tc);
    PyDict_SetItemString(res, "body_font_size", o_bh); Py_DECREF(o_bh);
    PyDict_SetItemString(res, "two_column", o_2c); Py_DECREF(o_2c);
    sb_free(&md);
    return res;
}

/* ============================================================================
 * Direct C99 <-> libpdfium.so Native PDF Document Engine (Zero Python/ctypes FFI)
 * Dynamically resolves already-loaded libpdfium.so symbols via dlopen(RTLD_NOLOAD)
 * so the entire document (load -> text -> char boxes -> vector rules -> C99 layout
 * & table reconstruction) executes in a single GIL-released native C99 pass.
 * ============================================================================ */

typedef struct {
    int loaded;
    void *handle;
    void *(*LoadMemDocument)(const void *data, int size, const char *password);
    void (*CloseDocument)(void *doc);
    unsigned long (*GetLastError)(void);
    int (*GetPageCount)(void *doc);
    void *(*LoadPage)(void *doc, int page_index);
    void (*ClosePage)(void *page);
    int (*GetPageSizeByIndex)(void *doc, int page_index, double *w, double *h);
    void *(*TextLoadPage)(void *page);
    void (*TextClosePage)(void *tp);
    int (*TextCountChars)(void *tp);
    int (*TextGetText)(void *tp, int start, int count, uint16_t *buf);
    unsigned int (*TextGetUnicode)(void *tp, int idx);
    int (*TextGetCharBox)(void *tp, int idx, double *left, double *right, double *bottom, double *top);
    float (*TextGetCharAngle)(void *tp, int idx);
    double (*TextGetFontSize)(void *tp, int idx);
    int (*TextGetFontWeight)(void *tp, int idx);
    int (*PageCountObjects)(void *page);
    void *(*PageGetObject)(void *page, int idx);
    int (*PageObjGetType)(void *obj);
    int (*PageObjGetBounds)(void *obj, float *l, float *b, float *r, float *t);
    int (*FormObjCountObjects)(void *form);
    void *(*FormObjGetObject)(void *form, unsigned long idx);
    int (*PathCountSegments)(void *path);
    unsigned long (*GetMetaText)(void *doc, const char *tag, void *buf, unsigned long buflen);
    void *(*BookmarkGetFirstChild)(void *doc, void *bm);
    void *(*BookmarkGetNextSibling)(void *doc, void *bm);
    unsigned long (*BookmarkGetTitle)(void *bm, void *buf, unsigned long buflen);
} PdfiumApi;

static PdfiumApi g_pdfium = {0};
static pthread_mutex_t g_pdfium_mutex = PTHREAD_MUTEX_INITIALIZER;

static int pdfium_ensure_loaded(const char *lib_path) {
    if (g_pdfium.loaded) return 1;
    void *h = NULL;
    if (lib_path && lib_path[0] != '\0') {
#ifdef RTLD_NOLOAD
        h = dlopen(lib_path, RTLD_NOLOAD | RTLD_LAZY);
#endif
        if (!h) h = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) return 0;

    g_pdfium.handle = h;
    void (*init_lib)(void) = (void (*)(void))dlsym(h, "FPDF_InitLibrary");
    g_pdfium.LoadMemDocument = (void *(*)(const void *, int, const char *))dlsym(h, "FPDF_LoadMemDocument");
    g_pdfium.CloseDocument = (void (*)(void *))dlsym(h, "FPDF_CloseDocument");
    g_pdfium.GetLastError = (unsigned long (*)(void))dlsym(h, "FPDF_GetLastError");
    g_pdfium.GetPageCount = (int (*)(void *))dlsym(h, "FPDF_GetPageCount");
    g_pdfium.LoadPage = (void *(*)(void *, int))dlsym(h, "FPDF_LoadPage");
    g_pdfium.ClosePage = (void (*)(void *))dlsym(h, "FPDF_ClosePage");
    g_pdfium.GetPageSizeByIndex = (int (*)(void *, int, double *, double *))dlsym(h, "FPDF_GetPageSizeByIndex");
    g_pdfium.TextLoadPage = (void *(*)(void *))dlsym(h, "FPDFText_LoadPage");
    g_pdfium.TextClosePage = (void (*)(void *))dlsym(h, "FPDFText_ClosePage");
    g_pdfium.TextCountChars = (int (*)(void *))dlsym(h, "FPDFText_CountChars");
    g_pdfium.TextGetText = (int (*)(void *, int, int, uint16_t *))dlsym(h, "FPDFText_GetText");
    g_pdfium.TextGetUnicode = (unsigned int (*)(void *, int))dlsym(h, "FPDFText_GetUnicode");
    g_pdfium.TextGetCharBox = (int (*)(void *, int, double *, double *, double *, double *))dlsym(h, "FPDFText_GetCharBox");
    g_pdfium.TextGetCharAngle = (float (*)(void *, int))dlsym(h, "FPDFText_GetCharAngle");
    g_pdfium.TextGetFontSize = (double (*)(void *, int))dlsym(h, "FPDFText_GetFontSize");
    g_pdfium.TextGetFontWeight = (int (*)(void *, int))dlsym(h, "FPDFText_GetFontWeight");
    g_pdfium.PageCountObjects = (int (*)(void *))dlsym(h, "FPDFPage_CountObjects");
    g_pdfium.PageGetObject = (void *(*)(void *, int))dlsym(h, "FPDFPage_GetObject");
    g_pdfium.PageObjGetType = (int (*)(void *))dlsym(h, "FPDFPageObj_GetType");
    g_pdfium.PageObjGetBounds = (int (*)(void *, float *, float *, float *, float *))dlsym(h, "FPDFPageObj_GetBounds");
    g_pdfium.FormObjCountObjects = (int (*)(void *))dlsym(h, "FPDFFormObj_CountObjects");
    g_pdfium.FormObjGetObject = (void *(*)(void *, unsigned long))dlsym(h, "FPDFFormObj_GetObject");
    g_pdfium.PathCountSegments = (int (*)(void *))dlsym(h, "FPDFPath_CountSegments");
    g_pdfium.GetMetaText = (unsigned long (*)(void *, const char *, void *, unsigned long))dlsym(h, "FPDF_GetMetaText");
    g_pdfium.BookmarkGetFirstChild = (void *(*)(void *, void *))dlsym(h, "FPDFBookmark_GetFirstChild");
    g_pdfium.BookmarkGetNextSibling = (void *(*)(void *, void *))dlsym(h, "FPDFBookmark_GetNextSibling");
    g_pdfium.BookmarkGetTitle = (unsigned long (*)(void *, void *, unsigned long))dlsym(h, "FPDFBookmark_GetTitle");

    if (!g_pdfium.LoadMemDocument || !g_pdfium.CloseDocument || !g_pdfium.GetPageCount ||
        !g_pdfium.LoadPage || !g_pdfium.ClosePage || !g_pdfium.GetPageSizeByIndex ||
        !g_pdfium.TextLoadPage || !g_pdfium.TextClosePage || !g_pdfium.TextCountChars ||
        !g_pdfium.TextGetText || !g_pdfium.TextGetUnicode || !g_pdfium.TextGetCharBox ||
        !g_pdfium.TextGetFontSize || !g_pdfium.TextGetFontWeight ||
        !g_pdfium.PageCountObjects || !g_pdfium.PageGetObject || !g_pdfium.PageObjGetType ||
        !g_pdfium.PageObjGetBounds) {
        return 0;
    }
    if (init_lib) init_lib();
    g_pdfium.loaded = 1;
    return 1;
}

static int pdf_u16_is_dot_leader_char(uint16_t u) {
    return u == '.' || u == 0x2024 || u == 0x2025 || u == 0x2026 || u == 0x00B7 || u == 0x2022 || u == '_' || u == '-';
}

static int pdf_u16_is_single_dot_char(uint16_t u) {
    return u == '.' || u == 0x2024 || u == 0x2025 || u == 0x2026 || u == 0x00B7 || u == 0x2022;
}

static int pdf_u16_is_dot_leader_run(const uint16_t *u, int start, int end) {
    int n = end - start;
    if (n < 3) return 0;
    for (int i = start; i < end; i++) {
        if (!pdf_u16_is_dot_leader_char(u[i])) return 0;
    }
    return 1;
}

static void pdf_u16_to_normalized_utf8(
    const uint16_t *u,
    int start,
    int end,
    int trailing_soft_hyph,
    char **out_text,
    size_t *out_len,
    int *out_soft_hyph
) {
    StrBuf sb;
    sb_init(&sb, (size_t)((end - start) * 2 + 16));
    int soft_hyph = trailing_soft_hyph ? 1 : 0;
    for (int i = start; i < end; i++) {
        uint32_t cp = u[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < end && u[i + 1] >= 0xDC00 && u[i + 1] <= 0xDFFF) {
            cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)u[i + 1] - 0xDC00u));
            i++;
        }
        if (cp == 0x02 || cp == 0xAD) { soft_hyph = 1; continue; }
        if (cp == 0xA0 || cp == '\r' || cp == '\n' || cp == '\t' || cp == ' ') {
            if (sb.len > 0 && sb.data[sb.len - 1] != ' ') sb_putc(&sb, ' ');
            continue;
        }
        if (cp < 0x20) continue;
        if (cp == 0xFB00) { sb_puts(&sb, "ff", 2); continue; }
        if (cp == 0xFB01) { sb_puts(&sb, "fi", 2); continue; }
        if (cp == 0xFB02) { sb_puts(&sb, "fl", 2); continue; }
        if (cp == 0xFB03) { sb_puts(&sb, "ffi", 3); continue; }
        if (cp == 0xFB04) { sb_puts(&sb, "ffl", 3); continue; }
        sb_put_utf8(&sb, cp);
    }
    while (sb.len > 0 && sb.data[sb.len - 1] == ' ') sb.len--;
    sb.data[sb.len] = '\0';
    *out_text = sb.data;
    *out_len = sb.len;
    *out_soft_hyph = soft_hyph;
}

typedef struct {
    PdfSpan *items;
    int count;
    int cap;
    uint8_t *is_single_dot;
} PdfSpanVec;

static void pdf_span_vec_push(
    PdfSpanVec *sv,
    double l, double b, double r, double t,
    double fs, int fw,
    const uint16_t *u, int start, int end, int trailing_soft_hyph,
    double page_h
) {
    if (end <= start) return;
    if (pdf_u16_is_dot_leader_run(u, start, end)) return;
    if (r < l) { double tmp = l; l = r; r = tmp; }
    if (t < b) { double tmp = b; b = t; t = tmp; }
    double w = r - l, h = t - b;

    char *clean = NULL;
    size_t clen = 0;
    int soft_hyph = 0;
    pdf_u16_to_normalized_utf8(u, start, end, trailing_soft_hyph, &clean, &clen, &soft_hyph);
    if (clen == 0) { free(clean); return; }
    if (h > w * 2.2 && clen >= 6 && h > 40.0) { free(clean); return; }
    if ((b < page_h * 0.055 || t > page_h * 0.945) && pdf_is_margin_page_number(clean, clen)) {
        free(clean);
        return;
    }

    if (sv->count >= sv->cap) {
        int nc = sv->cap > 0 ? sv->cap * 2 : 256;
        sv->items = (PdfSpan *)realloc(sv->items, (size_t)nc * sizeof(PdfSpan));
        sv->is_single_dot = (uint8_t *)realloc(sv->is_single_dot, (size_t)nc * sizeof(uint8_t));
        sv->cap = nc;
    }
    double eff_h = (fs > 2.5 && fs < 80.0) ? fs : h;
    if (eff_h < 4.0) eff_h = 4.0;
    if (eff_h > 72.0) eff_h = 72.0;
    double box_h = (h >= 3.5 && h <= 72.0) ? h : eff_h;

    PdfSpan *sp = &sv->items[sv->count];
    sp->left = l;
    sp->bottom = b;
    sp->right = r;
    sp->top = t;
    sp->eff_h = eff_h;
    sp->box_h = box_h;
    sp->weight = fw;
    sp->soft_hyphen = soft_hyph;
    sp->text = clean;
    sp->len = clen;
    sv->is_single_dot[sv->count] = (end - start == 1 && !trailing_soft_hyph && pdf_u16_is_single_dot_char(u[start])) ? 1 : 0;
    sv->count++;
}

typedef struct {
    PdfHRule *h;
    int hn;
    int hcap;
    PdfVRule *v;
    int vn;
    int vcap;
} PdfRuleVec;

static void pdf_rule_vec_push_h(PdfRuleVec *rv, double l, double y, double r) {
    if (rv->hn >= rv->hcap) {
        int nc = rv->hcap > 0 ? rv->hcap * 2 : 64;
        rv->h = (PdfHRule *)realloc(rv->h, (size_t)nc * sizeof(PdfHRule));
        rv->hcap = nc;
    }
    rv->h[rv->hn].left = l < r ? l : r;
    rv->h[rv->hn].y = y;
    rv->h[rv->hn].right = l < r ? r : l;
    rv->hn++;
}

static void pdf_rule_vec_push_v(PdfRuleVec *rv, double x, double b, double t) {
    if (rv->vn >= rv->vcap) {
        int nc = rv->vcap > 0 ? rv->vcap * 2 : 64;
        rv->v = (PdfVRule *)realloc(rv->v, (size_t)nc * sizeof(PdfVRule));
        rv->vcap = nc;
    }
    rv->v[rv->vn].x = x;
    rv->v[rv->vn].bottom = b < t ? b : t;
    rv->v[rv->vn].top = b < t ? t : b;
    rv->vn++;
}

static void pdfium_collect_rules_rec(void *page, void *form, int depth, int max_depth, PdfRuleVec *rv) {
    int n_objs = form ? (g_pdfium.FormObjCountObjects ? g_pdfium.FormObjCountObjects(form) : 0)
                      : g_pdfium.PageCountObjects(page);
    if (n_objs <= 0) return;
    for (int i = 0; i < n_objs; i++) {
        void *obj = form ? (g_pdfium.FormObjGetObject ? g_pdfium.FormObjGetObject(form, (unsigned long)i) : NULL)
                         : g_pdfium.PageGetObject(page, i);
        if (!obj) continue;
        int otype = g_pdfium.PageObjGetType(obj);
        if (otype == 2 /* FPDF_PAGEOBJ_PATH */) {
            float fl = 0.0f, fb = 0.0f, fr = 0.0f, ft = 0.0f;
            if (!g_pdfium.PageObjGetBounds(obj, &fl, &fb, &fr, &ft)) continue;
            double l = (double)fl, b = (double)fb, r = (double)fr, t = (double)ft;
            if (r < l) { double tmp = l; l = r; r = tmp; }
            if (t < b) { double tmp = b; b = t; t = tmp; }
            double w = r - l, h = t - b;
            if (w >= 18.0 && h <= 3.5) {
                pdf_rule_vec_push_h(rv, l, 0.5 * (b + t), r);
            } else if (h >= 12.0 && w <= 3.5) {
                pdf_rule_vec_push_v(rv, 0.5 * (l + r), b, t);
            } else if (w >= 18.0 && h >= 10.0 && g_pdfium.PathCountSegments) {
                int sc = g_pdfium.PathCountSegments(obj);
                if (sc >= 4 && sc <= 6) {
                    pdf_rule_vec_push_h(rv, l, b, r);
                    pdf_rule_vec_push_h(rv, l, t, r);
                    pdf_rule_vec_push_v(rv, l, b, t);
                    pdf_rule_vec_push_v(rv, r, b, t);
                }
            }
        } else if (otype == 5 /* FPDF_PAGEOBJ_FORM */ && depth + 1 < max_depth) {
            pdfium_collect_rules_rec(page, obj, depth + 1, max_depth, rv);
        }
    }
}

static int pdfium_has_image_rec(void *page, void *form, int depth, int max_depth) {
    int n_objs = form ? (g_pdfium.FormObjCountObjects ? g_pdfium.FormObjCountObjects(form) : 0)
                      : g_pdfium.PageCountObjects(page);
    for (int i = 0; i < n_objs; i++) {
        void *obj = form ? (g_pdfium.FormObjGetObject ? g_pdfium.FormObjGetObject(form, (unsigned long)i) : NULL)
                         : g_pdfium.PageGetObject(page, i);
        if (!obj) continue;
        int otype = g_pdfium.PageObjGetType(obj);
        if (otype == 3 /* FPDF_PAGEOBJ_IMAGE */) return 1;
        if (otype == 5 /* FPDF_PAGEOBJ_FORM */ && depth + 1 < max_depth) {
            if (pdfium_has_image_rec(page, obj, depth + 1, max_depth)) return 1;
        }
    }
    return 0;
}

static void pdfium_read_meta_utf8(void *doc, const char *tag, StrBuf *out) {
    if (!g_pdfium.GetMetaText) return;
    unsigned long nbytes = g_pdfium.GetMetaText(doc, tag, NULL, 0);
    if (nbytes <= 2 || nbytes > 4096) return;
    uint16_t *buf = (uint16_t *)malloc(nbytes + 4);
    if (!buf) return;
    unsigned long got = g_pdfium.GetMetaText(doc, tag, buf, nbytes);
    int n_u16 = (int)(got / 2);
    while (n_u16 > 0 && buf[n_u16 - 1] == 0) n_u16--;
    char *txt = NULL;
    size_t len = 0;
    int sh = 0;
    if (n_u16 > 0) {
        pdf_u16_to_normalized_utf8(buf, 0, n_u16, 0, &txt, &len, &sh);
        if (len > 0) sb_puts(out, txt, len);
        free(txt);
    }
    free(buf);
}

static void pdfium_collect_toc_rec(void *doc, void *parent, char **toc, int *toc_n, int max_toc, int depth) {
    if (!g_pdfium.BookmarkGetFirstChild || !g_pdfium.BookmarkGetNextSibling || !g_pdfium.BookmarkGetTitle) return;
    if (depth > 4 || *toc_n >= max_toc) return;
    void *bm = g_pdfium.BookmarkGetFirstChild(doc, parent);
    while (bm && *toc_n < max_toc) {
        unsigned long nbytes = g_pdfium.BookmarkGetTitle(bm, NULL, 0);
        if (nbytes > 2 && nbytes < 2048) {
            uint16_t *buf = (uint16_t *)malloc(nbytes + 4);
            if (buf) {
                unsigned long got = g_pdfium.BookmarkGetTitle(bm, buf, nbytes);
                int n_u16 = (int)(got / 2);
                while (n_u16 > 0 && buf[n_u16 - 1] == 0) n_u16--;
                if (n_u16 > 0) {
                    char *txt = NULL;
                    size_t len = 0;
                    int sh = 0;
                    pdf_u16_to_normalized_utf8(buf, 0, n_u16, 0, &txt, &len, &sh);
                    if (len > 0) {
                        if (len > 120) { len = 120; txt[len] = '\0'; }
                        int dup = 0;
                        for (int k = 0; k < *toc_n; k++) {
                            if (ascii_strncasecmp(toc[k], txt, len) == 0 && strlen(toc[k]) == len) { dup = 1; break; }
                        }
                        if (!dup) toc[(*toc_n)++] = txt;
                        else free(txt);
                    } else {
                        free(txt);
                    }
                }
                free(buf);
            }
        }
        pdfium_collect_toc_rec(doc, bm, toc, toc_n, max_toc, depth + 1);
        bm = g_pdfium.BookmarkGetNextSibling(doc, bm);
    }
}

static double pdf_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static PyObject *py_extract_pdf_document_native(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *data_obj = NULL;
    int max_chars = 18000;
    int max_pages = 40;
    const char *lib_path = NULL;
    if (!PyArg_ParseTuple(args, "Oiis", &data_obj, &max_chars, &max_pages, &lib_path)) {
        return NULL;
    }

    Py_buffer view;
    if (PyObject_GetBuffer(data_obj, &view, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    if (view.len < 8) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }

    int ok_open = 0;
    int encrypted_pdf = 0;
    unsigned long pdf_err = 0;
    int page_count = 0;
    int pages_extracted = 0;
    int total_tables = 0;
    int two_col_pages = 0;
    int image_only_pages = 0;
    long long text_chars_total = 0;
    double c_struct_ms = 0.0;

    StrBuf doc_md;
    StrBuf meta_title;
    StrBuf meta_author;
    sb_init(&doc_md, 16384);
    sb_init(&meta_title, 128);
    sb_init(&meta_author, 128);

    char *headings[24];
    int heading_n = 0;
    char *toc_headings[24];
    int toc_n = 0;
    PdfTableVec all_tables;
    pdf_table_vec_init(&all_tables);

    int loaded_api = 0;

    Py_BEGIN_ALLOW_THREADS
    pthread_mutex_lock(&g_pdfium_mutex);
    loaded_api = pdfium_ensure_loaded(lib_path);
    if (loaded_api) {
        void *doc = g_pdfium.LoadMemDocument(view.buf, (int)view.len, NULL);
        if (!doc) {
            pdf_err = g_pdfium.GetLastError ? g_pdfium.GetLastError() : 0;
            if (pdf_err == 4UL /* FPDF_ERR_PASSWORD */) encrypted_pdf = 1;
        } else {
            ok_open = 1;
            page_count = g_pdfium.GetPageCount(doc);
            pdfium_read_meta_utf8(doc, "Title", &meta_title);
            pdfium_read_meta_utf8(doc, "Author", &meta_author);
            pdfium_collect_toc_rec(doc, NULL, toc_headings, &toc_n, 24, 0);

            int pages_to_scan = page_count < max_pages ? page_count : max_pages;
            double body_font_size = 0.0;

            uint16_t *u16_buf = NULL;
            int u16_cap = 0;
            StrBuf page_md;
            sb_init(&page_md, 4096);

            for (int pidx = 0; pidx < pages_to_scan; pidx++) {
                void *page = g_pdfium.LoadPage(doc, pidx);
                if (!page) {
                    pages_extracted++;
                    continue;
                }
                double pw = 612.0, ph = 792.0;
                g_pdfium.GetPageSizeByIndex(doc, pidx, &pw, &ph);
                if (pw < 50.0) pw = 612.0;
                if (ph < 50.0) ph = 792.0;

                void *tp = g_pdfium.TextLoadPage(page);
                int n_chars = tp ? g_pdfium.TextCountChars(tp) : 0;

                if (n_chars < 15) {
                    if (pdfium_has_image_rec(page, NULL, 0, 2)) image_only_pages++;
                    if (tp) g_pdfium.TextClosePage(tp);
                    g_pdfium.ClosePage(page);
                    pages_extracted++;
                    continue;
                }
                text_chars_total += n_chars;

                if (n_chars + 4 > u16_cap) {
                    int ncap = (n_chars + 4) < 8192 ? 8192 : (n_chars + 4);
                    uint16_t *nb = (uint16_t *)realloc(u16_buf, (size_t)ncap * sizeof(uint16_t));
                    if (nb) { u16_buf = nb; u16_cap = ncap; }
                }
                int got = g_pdfium.TextGetText(tp, 0, n_chars, u16_buf);
                if (got - 1 != n_chars) {
                    for (int ci = 0; ci < n_chars; ci++) {
                        unsigned int u = g_pdfium.TextGetUnicode(tp, ci);
                        u16_buf[ci] = (uint16_t)(u <= 0xFFFFu ? u : '?');
                    }
                    u16_buf[n_chars] = 0;
                }

                /* Extract zero-duplication word spans directly from PDFium in C99 */
                PdfSpanVec sv = {0};
                int idx = 0;
                while (idx < n_chars) {
                    uint16_t ch = u16_buf[idx];
                    if (ch <= ' ' || ch == 0x00A0) { idx++; continue; }
                    int start = idx;
                    while (idx < n_chars && u16_buf[idx] > ' ' && u16_buf[idx] != 0x00A0) idx++;
                    int end = idx;
                    int trailing_sh = 0;
                    if (idx < n_chars && u16_buf[idx] == 0x02) {
                        trailing_sh = 1;
                        idx++;
                    }
                    if (pdf_u16_is_dot_leader_run(u16_buf, start, end)) continue;
                    if (g_pdfium.TextGetCharAngle) {
                        float ang = g_pdfium.TextGetCharAngle(tp, start);
                        if (fabsf(ang) > 0.25f) continue;
                    }
                    double sl = 0.0, sr = 0.0, sb = 0.0, st = 0.0;
                    if (!g_pdfium.TextGetCharBox(tp, start, &sl, &sr, &sb, &st)) continue;
                    double fs = g_pdfium.TextGetFontSize(tp, start);
                    int fw = g_pdfium.TextGetFontWeight(tp, start);

                    int tok_len = end - start;
                    if (tok_len > 1) {
                        double el = 0.0, er = 0.0, eb = 0.0, et = 0.0;
                        if (g_pdfium.TextGetCharBox(tp, end - 1, &el, &er, &eb, &et)) {
                            double eff_h = (fs > 2.5 && fs < 80.0) ? fs : ((st - sb) > 6.0 ? (st - sb) : 6.0);
                            double max_w = (double)tok_len * eff_h * 1.15;
                            if (max_w < eff_h * 4.0) max_w = eff_h * 4.0;
                            double y_tol = eff_h * 0.65;
                            if (y_tol < 4.0) y_tol = 4.0;
                            if (fabs(eb - sb) > y_tol || (er - sl) > max_w || er < sl) {
                                int sub_start = start;
                                double pl = sl, pr = sr, pb = sb, pt = st;
                                double cur_fs = fs;
                                int cur_fw = fw;
                                double sub_ytol = eff_h * 0.55;
                                if (sub_ytol < 3.5) sub_ytol = 3.5;
                                double sub_xtol = eff_h * 0.55;
                                if (sub_xtol < 4.0) sub_xtol = 4.0;
                                for (int k = start + 1; k < end; k++) {
                                    double kl = 0.0, kr = 0.0, kb = 0.0, kt = 0.0;
                                    if (!g_pdfium.TextGetCharBox(tp, k, &kl, &kr, &kb, &kt)) continue;
                                    if (fabs(kb - pb) > sub_ytol || (kl - pr) > sub_xtol || kl < pl - eff_h) {
                                        pdf_span_vec_push(&sv, pl, pb, pr, pt, cur_fs, cur_fw, u16_buf, sub_start, k, 0, ph);
                                        sub_start = k;
                                        pl = kl; pr = kr; pb = kb; pt = kt;
                                        cur_fs = g_pdfium.TextGetFontSize(tp, k);
                                        cur_fw = g_pdfium.TextGetFontWeight(tp, k);
                                    } else {
                                        if (kl < pl) pl = kl;
                                        if (kr > pr) pr = kr;
                                        if (kb < pb) pb = kb;
                                        if (kt > pt) pt = kt;
                                    }
                                }
                                pdf_span_vec_push(&sv, pl, pb, pr, pt, cur_fs, cur_fw, u16_buf, sub_start, end, trailing_sh, ph);
                                continue;
                            }
                            if (el < sl) sl = el;
                            if (er > sr) sr = er;
                            if (eb < sb) sb = eb;
                            if (et > st) st = et;
                        }
                    }
                    pdf_span_vec_push(&sv, sl, sb, sr, st, fs, fw, u16_buf, start, end, trailing_sh, ph);
                }

                /* Strip spaced dot-leader runs (e.g. ". . . . .") on the same baseline */
                int dst_n = 0;
                int si = 0;
                while (si < sv.count) {
                    if (sv.is_single_dot[si]) {
                        int sj = si + 1;
                        double ref_y = 0.5 * (sv.items[si].bottom + sv.items[si].top);
                        while (sj < sv.count && sv.is_single_dot[sj]) {
                            double jy = 0.5 * (sv.items[sj].bottom + sv.items[sj].top);
                            if (fabs(jy - ref_y) > 4.0) break;
                            sj++;
                        }
                        if (sj - si >= 3) {
                            for (int k = si; k < sj; k++) free(sv.items[k].text);
                            si = sj;
                            continue;
                        }
                    }
                    if (dst_n != si) sv.items[dst_n] = sv.items[si];
                    dst_n++;
                    si++;
                }
                free(sv.is_single_dot);

                /* Collect ALL vector grid rules directly in C99 (no 400-rule cap!) */
                PdfRuleVec rv = {0};
                pdfium_collect_rules_rec(page, NULL, 0, 3, &rv);

                g_pdfium.TextClosePage(tp);
                g_pdfium.ClosePage(page);

                /* Run native C99 layout + table structurer */
                double tc0 = pdf_now_ms();
                page_md.len = 0;
                page_md.data[0] = '\0';
                char *page_heads[32];
                int page_head_n = 0;
                int page_tbl_cnt = 0;
                int page_two_col = 0;
                int tbl_before = all_tables.count;

                pdf_structure_spans_native(
                    sv.items, dst_n, pw, ph, &body_font_size,
                    rv.h, rv.hn, rv.v, rv.vn,
                    &page_md, page_heads, &page_head_n, 32, &all_tables, &page_tbl_cnt, &page_two_col
                );
                c_struct_ms += (pdf_now_ms() - tc0);

                for (int ti = tbl_before; ti < all_tables.count; ti++) {
                    all_tables.items[ti].page = pidx + 1;
                }
                total_tables += page_tbl_cnt;
                if (page_two_col) two_col_pages++;

                for (int hi = 0; hi < page_head_n; hi++) {
                    size_t hl = strlen(page_heads[hi]);
                    if (hl > 140) { hl = 140; page_heads[hi][hl] = '\0'; }
                    int dup = 0;
                    for (int eh = 0; eh < heading_n; eh++) {
                        if (strlen(headings[eh]) == hl && ascii_strncasecmp(headings[eh], page_heads[hi], hl) == 0) {
                            dup = 1;
                            break;
                        }
                    }
                    if (!dup && heading_n < 24 && hl > 0) {
                        headings[heading_n++] = page_heads[hi];
                    } else {
                        free(page_heads[hi]);
                    }
                }

                /* Trim and append page markdown */
                size_t p_s = 0, p_e = page_md.len;
                while (p_s < p_e && isspace((unsigned char)page_md.data[p_s])) p_s++;
                while (p_e > p_s && isspace((unsigned char)page_md.data[p_e - 1])) p_e--;
                if (p_e > p_s) {
                    if (doc_md.len > 0) sb_puts(&doc_md, "\n\n", 2);
                    sb_puts(&doc_md, page_md.data + p_s, p_e - p_s);
                }

                free(rv.h);
                free(rv.v);
                for (int k = 0; k < dst_n; k++) free(sv.items[k].text);
                free(sv.items);

                pages_extracted++;
                if ((int)doc_md.len >= max_chars + 1200) break;
            }

            free(u16_buf);
            sb_free(&page_md);
            g_pdfium.CloseDocument(doc);
        }
    }
    pthread_mutex_unlock(&g_pdfium_mutex);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&view);

    if (!loaded_api) {
        sb_free(&doc_md); sb_free(&meta_title); sb_free(&meta_author);
        for (int i = 0; i < heading_n; i++) free(headings[i]);
        for (int i = 0; i < toc_n; i++) free(toc_headings[i]);
        pdf_table_vec_free(&all_tables);
        Py_RETURN_NONE;
    }

    PyObject *res = PyDict_New();
    if (!ok_open) {
        PyObject *o_ok = PyBool_FromLong(0);
        PyObject *o_enc = PyBool_FromLong(encrypted_pdf);
        PyObject *o_err = PyLong_FromUnsignedLong(pdf_err);
        PyDict_SetItemString(res, "ok", o_ok); Py_DECREF(o_ok);
        PyDict_SetItemString(res, "encrypted_pdf", o_enc); Py_DECREF(o_enc);
        PyDict_SetItemString(res, "pdf_error_code", o_err); Py_DECREF(o_err);
        sb_free(&doc_md); sb_free(&meta_title); sb_free(&meta_author);
        for (int i = 0; i < heading_n; i++) free(headings[i]);
        for (int i = 0; i < toc_n; i++) free(toc_headings[i]);
        pdf_table_vec_free(&all_tables);
        return res;
    }

    /* Merge TOC headings if layout detected fewer than 4 headings */
    if (heading_n < 4 && toc_n > 0) {
        for (int ti = 0; ti < toc_n && heading_n < 24; ti++) {
            size_t tl = strlen(toc_headings[ti]);
            int dup = 0;
            for (int eh = 0; eh < heading_n; eh++) {
                if (strlen(headings[eh]) == tl && ascii_strncasecmp(headings[eh], toc_headings[ti], tl) == 0) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                headings[heading_n++] = toc_headings[ti];
                toc_headings[ti] = NULL;
            }
        }
    }
    for (int i = 0; i < toc_n; i++) free(toc_headings[i]);

    PyObject *o_ok = PyBool_FromLong(1);
    PyObject *o_md = PyUnicode_DecodeUTF8(doc_md.data ? doc_md.data : "", (Py_ssize_t)doc_md.len, "replace");
    PyObject *o_title = utf8_text(meta_title.data ? meta_title.data : "");
    PyObject *o_author = utf8_text(meta_author.data ? meta_author.data : "");
    PyObject *o_heads = PyList_New((Py_ssize_t)heading_n);
    for (int i = 0; i < heading_n; i++) {
        PyList_SetItem(o_heads, (Py_ssize_t)i, utf8_text(headings[i]));
        free(headings[i]);
    }
    PyObject *o_tables = pdf_tables_to_pylist(&all_tables, 1);
    pdf_table_vec_free(&all_tables);

    PyObject *o_pc = PyLong_FromLong(page_count);
    PyObject *o_pe = PyLong_FromLong(pages_extracted);
    PyObject *o_tc = PyLong_FromLong(total_tables);
    PyObject *o_2c = PyLong_FromLong(two_col_pages);
    PyObject *o_im = PyLong_FromLong(image_only_pages);
    PyObject *o_txtc = PyLong_FromLongLong(text_chars_total);
    PyObject *o_cms = PyFloat_FromDouble(floor(c_struct_ms * 100.0 + 0.5) / 100.0);

    PyDict_SetItemString(res, "ok", o_ok); Py_DECREF(o_ok);
    PyDict_SetItemString(res, "markdown", o_md); Py_DECREF(o_md);
    PyDict_SetItemString(res, "meta_title", o_title); Py_DECREF(o_title);
    PyDict_SetItemString(res, "meta_author", o_author); Py_DECREF(o_author);
    PyDict_SetItemString(res, "headings", o_heads); Py_DECREF(o_heads);
    PyDict_SetItemString(res, "tables", o_tables); Py_DECREF(o_tables);
    PyDict_SetItemString(res, "page_count", o_pc); Py_DECREF(o_pc);
    PyDict_SetItemString(res, "pages_extracted", o_pe); Py_DECREF(o_pe);
    PyDict_SetItemString(res, "table_count", o_tc); Py_DECREF(o_tc);
    PyDict_SetItemString(res, "two_column_pages", o_2c); Py_DECREF(o_2c);
    PyDict_SetItemString(res, "image_only_pages", o_im); Py_DECREF(o_im);
    PyDict_SetItemString(res, "text_chars_total", o_txtc); Py_DECREF(o_txtc);
    PyDict_SetItemString(res, "c_parse_ms", o_cms); Py_DECREF(o_cms);

    sb_free(&doc_md);
    sb_free(&meta_title);
    sb_free(&meta_author);
    return res;
}

/* ============================================================================
 * Native C99 Deep Research Report Synthesizer (v5.0)
 * Multi-section cited report synthesis across extracted web & PDF sources
 * with token-Jaccard deduplication, source diversity balancing, and fact extraction.
 * ============================================================================ */

typedef struct {
    char *text;
    size_t len;
    int ref_idx;
    double base_score;
    int has_stat;
    uint64_t prefix_hash;
    TokenVec toks;
} ResClaim;

static double res_token_jaccard(const TokenVec *a, const TokenVec *b) {
    if (a->count == 0 || b->count == 0) return 0.0;
    size_t inter = 0;
    for (size_t i = 0; i < a->count; i++) {
        if (count_hash_hits(b, a->items[i].hash) > 0) inter++;
    }
    size_t uni = a->count + b->count - inter;
    return uni > 0 ? (double)inter / (double)uni : 0.0;
}

static int res_has_stat_signal(const char *s, size_t len) {
    int digits = 0;
    int special = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= '0' && c <= '9') digits++;
        if (c == '%' || c == '$') special = 1;
    }
    if (digits >= 2 && special) return 1;
    if (digits >= 4 && (contains_ci(s, len, "billion", 7) || contains_ci(s, len, "million", 7) ||
                        contains_ci(s, len, "triliun", 7) || contains_ci(s, len, "miliar", 6) ||
                        contains_ci(s, len, "2024", 4) || contains_ci(s, len, "2025", 4) ||
                        contains_ci(s, len, "2026", 4) || contains_ci(s, len, "idr", 3) ||
                        contains_ci(s, len, "usd", 3) || contains_ci(s, len, "rp", 2))) {
        return 1;
    }
    return 0;
}

static PyObject *py_synthesize_research_report(PyObject *self, PyObject *args) {
    (void)self;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    PyObject *subq_list = NULL;
    PyObject *src_list = NULL;
    int max_sections = 5;
    if (!PyArg_ParseTuple(args, "s#OO|i", &query, &qlen, &subq_list, &src_list, &max_sections)) {
        return NULL;
    }
    if (!PyList_Check(subq_list) || !PyList_Check(src_list)) {
        PyErr_SetString(PyExc_TypeError, "subqueries and sources must be lists");
        return NULL;
    }
    if (max_sections < 1) max_sections = 1;
    if (max_sections > 8) max_sections = 8;

    Py_ssize_t n_subq = PyList_Size(subq_list);
    if (n_subq > max_sections) n_subq = max_sections;
    char **subqs = (char **)calloc((size_t)(n_subq > 0 ? n_subq : 1), sizeof(char *));
    size_t *subq_lens = (size_t *)calloc((size_t)(n_subq > 0 ? n_subq : 1), sizeof(size_t));
    for (Py_ssize_t i = 0; i < n_subq; i++) {
        PyObject *o = PyList_GetItem(subq_list, i);
        if (o && PyUnicode_Check(o)) {
            Py_ssize_t sl = 0;
            const char *s = PyUnicode_AsUTF8AndSize(o, &sl);
            if (s && sl > 0) {
                subqs[i] = (char *)malloc((size_t)sl + 1);
                memcpy(subqs[i], s, (size_t)sl);
                subqs[i][sl] = '\0';
                subq_lens[i] = (size_t)sl;
            }
        }
    }

    Py_ssize_t n_src = PyList_Size(src_list);
    if (n_src > 20) n_src = 20;
    char **src_texts = (char **)calloc((size_t)(n_src > 0 ? n_src : 1), sizeof(char *));
    size_t *src_lens = (size_t *)calloc((size_t)(n_src > 0 ? n_src : 1), sizeof(size_t));
    int *src_refs = (int *)calloc((size_t)(n_src > 0 ? n_src : 1), sizeof(int));

    for (Py_ssize_t i = 0; i < n_src; i++) {
        PyObject *d = PyList_GetItem(src_list, i);
        if (!d || !PyDict_Check(d)) continue;
        PyObject *o_ref = PyDict_GetItemString(d, "ref_idx");
        src_refs[i] = (o_ref && PyLong_Check(o_ref)) ? (int)PyLong_AsLong(o_ref) : (int)(i + 1);
        PyObject *o_txt = PyDict_GetItemString(d, "text");
        if (!o_txt || !PyUnicode_Check(o_txt)) o_txt = PyDict_GetItemString(d, "markdown");
        if (o_txt && PyUnicode_Check(o_txt)) {
            Py_ssize_t sl = 0;
            const char *s = PyUnicode_AsUTF8AndSize(o_txt, &sl);
            if (s && sl > 0) {
                size_t cap = (size_t)sl > 8000 ? 8000 : (size_t)sl;
                src_texts[i] = (char *)malloc(cap + 1);
                memcpy(src_texts[i], s, cap);
                src_texts[i][cap] = '\0';
                src_lens[i] = cap;
            }
        }
    }

    StrBuf report, exec_sum;
    sb_init(&report, 4096);
    sb_init(&exec_sum, 1024);
    int cited_flags[32] = {0};
    int section_count = 0;
    int claim_count = 0;

    Py_BEGIN_ALLOW_THREADS
    TokenVec qtoks;
    tv_init(&qtoks);
    tokenize_into(query, (size_t)qlen, &qtoks, 28, 0);

    ResClaim *claims = (ResClaim *)calloc(480, sizeof(ResClaim));
    int claim_n = 0;

    for (Py_ssize_t sidx = 0; sidx < n_src && claim_n < 480; sidx++) {
        if (!src_texts[sidx] || src_lens[sidx] == 0) continue;
        const char *s = src_texts[sidx];
        size_t slen = src_lens[sidx];
        size_t pos = 0;
        int per_src = 0;
        while (pos < slen && claim_n < 480 && per_src < 40) {
            while (pos < slen && (isspace((unsigned char)s[pos]) || s[pos] == '#' || s[pos] == '-' || s[pos] == '*' || s[pos] == '|')) pos++;
            size_t start = pos;
            while (pos < slen) {
                if ((s[pos] == '.' || s[pos] == '!' || s[pos] == '?') &&
                    (pos + 1 >= slen || isspace((unsigned char)s[pos + 1]))) {
                    pos++;
                    break;
                }
                if (s[pos] == '\n' && pos + 1 < slen && s[pos + 1] == '\n') break;
                pos++;
            }
            size_t raw_len = pos - start;
            if (raw_len < 48 || raw_len > 360) continue;
            if (contains_ci(s + start, raw_len, "```", 3) || contains_ci(s + start, raw_len, "cookie", 6) ||
                contains_ci(s + start, raw_len, "subscribe", 9) || contains_ci(s + start, raw_len, "javascript", 10)) {
                continue;
            }
            char *clean = (char *)malloc(raw_len + 1);
            size_t clen = 0;
            for (size_t k = 0; k < raw_len; k++) {
                char ch = s[start + k];
                if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                if (ch == ' ' && (clen == 0 || clean[clen - 1] == ' ')) continue;
                clean[clen++] = ch;
            }
            while (clen > 0 && clean[clen - 1] == ' ') clen--;
            clean[clen] = '\0';
            if (clen < 45) { free(clean); continue; }

            ResClaim *c = &claims[claim_n];
            tv_init(&c->toks);
            tokenize_into(clean, clen, &c->toks, 48, 0);
            if (c->toks.count < 5) { tv_free(&c->toks); free(clean); continue; }

            int qhits = 0;
            for (size_t q = 0; q < qtoks.count; q++) {
                if (count_hash_hits(&c->toks, qtoks.items[q].hash) > 0) qhits++;
            }
            double sc = qtoks.count > 0 ? ((double)qhits / (double)qtoks.count) * 2.4 : 0.4;
            if (qlen >= 5 && contains_ci(clean, clen, query, (size_t)qlen)) sc += 0.7;
            int has_st = res_has_stat_signal(clean, clen);
            if (has_st) sc += 0.35;
            sc -= (double)sidx * 0.04;

            c->text = clean;
            c->len = clen;
            c->ref_idx = src_refs[sidx];
            c->base_score = sc;
            c->has_stat = has_st;
            c->prefix_hash = fnv1a_64(clean, clen < 36 ? clen : 36);
            claim_n++;
            per_src++;
        }
    }

    int *picked_global = (int *)calloc((size_t)(claim_n > 0 ? claim_n : 1), sizeof(int));
    int src_usage[32] = {0};

    /* 1. Executive Summary: top 4 diverse, highest-relevance claims */
    sb_put_cstr(&report, "## Executive Summary\n\n");
    int exec_picked = 0;
    for (int step = 0; step < 4 && claim_n > 0; step++) {
        int best = -1;
        double best_sc = -1e9;
        for (int i = 0; i < claim_n; i++) {
            if (picked_global[i]) continue;
            int r = claims[i].ref_idx;
            double pen = (r >= 0 && r < 32) ? src_usage[r] * 0.45 : 0.0;
            double sc = claims[i].base_score - pen;
            if (sc > best_sc) { best_sc = sc; best = i; }
        }
        if (best < 0 || best_sc < 0.25) break;
        /* Dedup against already picked */
        int dup = 0;
        for (int j = 0; j < claim_n; j++) {
            if (picked_global[j] == 2 &&
                (claims[j].prefix_hash == claims[best].prefix_hash ||
                 res_token_jaccard(&claims[j].toks, &claims[best].toks) >= 0.56)) {
                dup = 1; break;
            }
        }
        if (dup) { picked_global[best] = 1; step--; continue; }
        picked_global[best] = 2;
        if (claims[best].ref_idx >= 1 && claims[best].ref_idx < 32) {
            src_usage[claims[best].ref_idx]++;
            cited_flags[claims[best].ref_idx] = 1;
        }
        char refbuf[16];
        int rlen = snprintf(refbuf, sizeof(refbuf), " [%d]", claims[best].ref_idx);
        if (exec_picked > 0) sb_putc(&exec_sum, ' ');
        sb_puts(&exec_sum, claims[best].text, claims[best].len);
        if (rlen > 0) sb_puts(&exec_sum, refbuf, (size_t)rlen);
        exec_picked++;
        claim_count++;
    }
    if (exec_sum.len > 0) {
        sb_puts(&report, exec_sum.data, exec_sum.len);
        sb_puts(&report, "\n\n", 2);
        section_count++;
    }

    /* 2. Subquery Research Sections */
    for (Py_ssize_t sq = 0; sq < n_subq; sq++) {
        if (!subqs[sq] || subq_lens[sq] == 0) continue;
        TokenVec stoks;
        tv_init(&stoks);
        tokenize_into(subqs[sq], subq_lens[sq], &stoks, 20, 0);
        if (stoks.count == 0) { tv_free(&stoks); continue; }

        int sec_picks[4];
        int sec_n = 0;
        for (int step = 0; step < 3; step++) {
            int best = -1;
            double best_sc = -1e9;
            for (int i = 0; i < claim_n; i++) {
                if (picked_global[i]) continue;
                int hits = 0;
                for (size_t q = 0; q < stoks.count; q++) {
                    if (count_hash_hits(&claims[i].toks, stoks.items[q].hash) > 0) hits++;
                }
                if (hits == 0) continue;
                double sc = ((double)hits / (double)stoks.count) * 2.6 + claims[i].base_score * 0.45;
                int r = claims[i].ref_idx;
                if (r >= 0 && r < 32) sc -= src_usage[r] * 0.25;
                if (sc > best_sc) { best_sc = sc; best = i; }
            }
            if (best < 0 || best_sc < 0.45) break;
            int dup = 0;
            for (int j = 0; j < claim_n; j++) {
                if (picked_global[j] == 2 &&
                    (claims[j].prefix_hash == claims[best].prefix_hash ||
                     res_token_jaccard(&claims[j].toks, &claims[best].toks) >= 0.56)) {
                    dup = 1; break;
                }
            }
            if (dup) { picked_global[best] = 1; step--; continue; }
            picked_global[best] = 2;
            if (claims[best].ref_idx >= 1 && claims[best].ref_idx < 32) {
                src_usage[claims[best].ref_idx]++;
                cited_flags[claims[best].ref_idx] = 1;
            }
            sec_picks[sec_n++] = best;
            claim_count++;
        }
        tv_free(&stoks);

        if (sec_n > 0) {
            sb_put_cstr(&report, "## ");
            sb_puts(&report, subqs[sq], subq_lens[sq]);
            sb_puts(&report, "\n\n", 2);
            for (int k = 0; k < sec_n; k++) {
                ResClaim *c = &claims[sec_picks[k]];
                sb_puts(&report, "- ", 2);
                sb_puts(&report, c->text, c->len);
                char refbuf[16];
                int rlen = snprintf(refbuf, sizeof(refbuf), " [%d]\n", c->ref_idx);
                if (rlen > 0) sb_puts(&report, refbuf, (size_t)rlen);
            }
            sb_putc(&report, '\n');
            section_count++;
        }
    }

    /* 3. Key Facts & Figures (verified stat/date sentences not yet emitted) */
    int stat_picks[4];
    int stat_n = 0;
    for (int step = 0; step < 4; step++) {
        int best = -1;
        double best_sc = -1e9;
        for (int i = 0; i < claim_n; i++) {
            if (picked_global[i] || !claims[i].has_stat) continue;
            if (claims[i].base_score > best_sc) { best_sc = claims[i].base_score; best = i; }
        }
        if (best < 0 || best_sc < 0.35) break;
        int dup = 0;
        for (int j = 0; j < claim_n; j++) {
            if (picked_global[j] == 2 && res_token_jaccard(&claims[j].toks, &claims[best].toks) >= 0.56) {
                dup = 1; break;
            }
        }
        if (dup) { picked_global[best] = 1; step--; continue; }
        picked_global[best] = 2;
        if (claims[best].ref_idx >= 1 && claims[best].ref_idx < 32) cited_flags[claims[best].ref_idx] = 1;
        stat_picks[stat_n++] = best;
        claim_count++;
    }
    if (stat_n > 0) {
        sb_put_cstr(&report, "## Key Facts & Figures\n\n");
        for (int k = 0; k < stat_n; k++) {
            ResClaim *c = &claims[stat_picks[k]];
            sb_puts(&report, "- ", 2);
            sb_puts(&report, c->text, c->len);
            char refbuf[16];
            int rlen = snprintf(refbuf, sizeof(refbuf), " [%d]\n", c->ref_idx);
            if (rlen > 0) sb_puts(&report, refbuf, (size_t)rlen);
        }
        sb_putc(&report, '\n');
        section_count++;
    }

    free(picked_global);
    for (int i = 0; i < claim_n; i++) {
        free(claims[i].text);
        tv_free(&claims[i].toks);
    }
    free(claims);
    tv_free(&qtoks);
    Py_END_ALLOW_THREADS

    for (Py_ssize_t i = 0; i < n_subq; i++) free(subqs[i]);
    free(subqs);
    free(subq_lens);
    for (Py_ssize_t i = 0; i < n_src; i++) free(src_texts[i]);
    free(src_texts);
    free(src_lens);
    free(src_refs);

    PyObject *out = PyDict_New();
    PyObject *o_rep = PyUnicode_FromStringAndSize(report.data, (Py_ssize_t)report.len);
    PyObject *o_sum = PyUnicode_FromStringAndSize(exec_sum.data, (Py_ssize_t)exec_sum.len);
    PyObject *o_cit = PyList_New(0);
    for (int r = 1; r < 32; r++) {
        if (cited_flags[r]) {
            PyObject *num = PyLong_FromLong(r);
            PyList_Append(o_cit, num);
            Py_DECREF(num);
        }
    }
    PyObject *o_sc = PyLong_FromLong(section_count);
    PyObject *o_cc = PyLong_FromLong(claim_count);
    PyDict_SetItemString(out, "report_markdown", o_rep); Py_DECREF(o_rep);
    PyDict_SetItemString(out, "executive_summary", o_sum); Py_DECREF(o_sum);
    PyDict_SetItemString(out, "citations_used", o_cit); Py_DECREF(o_cit);
    PyDict_SetItemString(out, "section_count", o_sc); Py_DECREF(o_sc);
    PyDict_SetItemString(out, "claim_count", o_cc); Py_DECREF(o_cc);
    sb_free(&report);
    sb_free(&exec_sum);
    return out;
}

/* ---------- Python Binding: simhash64(text) ---------- */
static PyObject *py_simhash64(PyObject *self, PyObject *args) {
    (void)self;
    const char *text = NULL;
    Py_ssize_t len = 0;
    if (!PyArg_ParseTuple(args, "s#", &text, &len)) return NULL;

    uint64_t fp = 0ULL;
    Py_BEGIN_ALLOW_THREADS
    fp = c_simhash64(text, (size_t)len);
    Py_END_ALLOW_THREADS

    char hexbuf[20];
    snprintf(hexbuf, sizeof(hexbuf), "%016llx", (unsigned long long)fp);
    PyObject *out = PyDict_New();
    if (!out) return NULL;
    PyObject *o_int = PyLong_FromUnsignedLongLong((unsigned long long)fp);
    PyObject *o_hex = PyUnicode_FromString(hexbuf);
    PyDict_SetItemString(out, "hash", o_int); Py_XDECREF(o_int);
    PyDict_SetItemString(out, "hex", o_hex); Py_XDECREF(o_hex);
    return out;
}

/* ---------- Python Binding: cluster_near_duplicates(docs, max_hamming=10, min_jaccard=0.48) ---------- */
typedef struct {
    const char *title;
    size_t title_len;
    const char *snippet;
    size_t snippet_len;
    const char *domain;
    size_t domain_len;
    uint64_t domain_hash;
    uint64_t fp;
    uint64_t t_hashes[24];
    int t_cnt;
    uint64_t b_hashes[56];
    int b_cnt;
    int dup_of;
    int dup_hamming;
    double dup_sim;
    int same_dom_dup;
} ClusterDoc;

/* 40-byte L1d-resident canonical summary header (500 docs = 20 KB, fits inside 48 KiB L1d!) */
typedef struct {
    uint64_t fp;
    uint64_t b_bloom0;
    uint64_t b_bloom1;
    uint64_t t_bloom;
    uint32_t dom_hash32;
    uint16_t b_cnt;
    uint16_t t_cnt;
    int idx;
} CanonHot;

static inline int dedup_sort_hashes_128(
    const uint64_t *raw, size_t raw_n, uint64_t *dst, int max_n,
    uint64_t *out_b0, uint64_t *out_b1
) {
    int cnt = 0;
    uint64_t b0 = 0ULL, b1 = 0ULL;
    for (size_t i = 0; i < raw_n && cnt < max_n; i++) {
        uint64_t h = raw[i];
        int lo = 0, hi = cnt;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (dst[mid] < h) lo = mid + 1;
            else hi = mid;
        }
        if (lo < cnt && dst[lo] == h) continue;
        for (int k = cnt; k > lo; k--) dst[k] = dst[k - 1];
        dst[lo] = h;
        cnt++;
        uint32_t bit = (uint32_t)(h & 127u);
        if (bit < 64u) b0 |= (1ULL << bit);
        else b1 |= (1ULL << (bit - 64u));
    }
    *out_b0 = b0;
    *out_b1 = b1;
    return cnt;
}

static inline int dedup_sort_hashes_64(
    const uint64_t *raw, size_t raw_n, uint64_t *dst, int max_n,
    uint64_t *out_bloom
) {
    int cnt = 0;
    uint64_t b = 0ULL;
    for (size_t i = 0; i < raw_n && cnt < max_n; i++) {
        uint64_t h = raw[i];
        int lo = 0, hi = cnt;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (dst[mid] < h) lo = mid + 1;
            else hi = mid;
        }
        if (lo < cnt && dst[lo] == h) continue;
        for (int k = cnt; k > lo; k--) dst[k] = dst[k - 1];
        dst[lo] = h;
        cnt++;
        b |= (1ULL << (h & 63u));
    }
    *out_bloom = b;
    return cnt;
}

static inline double merge_jaccard_sorted(const uint64_t *a, int na, const uint64_t *b, int nb) {
    int inter = 0, i = 0, j = 0;
    while (i < na && j < nb) {
        uint64_t ha = a[i], hb = b[j];
        if (ha == hb) { inter++; i++; j++; }
        else if (ha < hb) i++;
        else j++;
    }
    int uni = na + nb - inter;
    return uni > 0 ? (double)inter / (double)uni : 0.0;
}

static inline void u64_to_hex16(uint64_t v, char out[17]) {
    static const char HEX[16] = "0123456789abcdef";
    for (int k = 15; k >= 0; k--) {
        out[k] = HEX[v & 15u];
        v >>= 4;
    }
    out[16] = '\0';
}

static PyObject *py_cluster_near_duplicates(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *doc_list = NULL;
    int max_hamming = 10;
    double min_jaccard = 0.48;
    if (!PyArg_ParseTuple(args, "O|id", &doc_list, &max_hamming, &min_jaccard)) return NULL;
    if (!PyList_Check(doc_list)) {
        PyErr_SetString(PyExc_TypeError, "docs must be a list of dicts");
        return NULL;
    }
    if (max_hamming < 0) max_hamming = 0;
    if (max_hamming > 32) max_hamming = 32;

    Py_ssize_t n = PyList_Size(doc_list);
    if (n == 0) {
        PyObject *empty = PyDict_New();
        PyObject *el1 = PyList_New(0);
        PyObject *ed1 = PyDict_New();
        PyObject *el2 = PyList_New(0);
        PyObject *ez = PyLong_FromLong(0);
        PyDict_SetItemString(empty, "canonical_indices", el1); Py_DECREF(el1);
        PyDict_SetItemString(empty, "clusters", ed1); Py_DECREF(ed1);
        PyDict_SetItemString(empty, "simhashes", el2); Py_DECREF(el2);
        PyDict_SetItemString(empty, "duplicates_collapsed", ez); Py_DECREF(ez);
        return empty;
    }

    ClusterDoc *items = (ClusterDoc *)calloc((size_t)n, sizeof(ClusterDoc));
    CanonHot *canon = (CanonHot *)malloc((size_t)n * sizeof(CanonHot));
    if (!items || !canon) {
        free(items);
        free(canon);
        return PyErr_NoMemory();
    }

    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *obj = PyList_GetItem(doc_list, i);
        items[i].dup_of = -1;
        if (PyDict_Check(obj)) {
            items[i].title = borrow_dict_str_k(obj, g_keys.title, &items[i].title_len);
            items[i].snippet = borrow_dict_str_k(obj, g_keys.snippet, &items[i].snippet_len);
            items[i].domain = borrow_dict_str_k(obj, g_keys.domain, &items[i].domain_len);
        }
    }

    int canon_n = 0;
    int collapsed = 0;

    Py_BEGIN_ALLOW_THREADS
    uint64_t raw_toks[180];
    for (Py_ssize_t i = 0; i < n; i++) {
        size_t tl = items[i].title_len > 300 ? 300 : items[i].title_len;
        size_t sl = items[i].snippet_len > 650 ? 650 : items[i].snippet_len;

        /* Single-pass tokenization of title + snippet (reused for SimHash64, t_hashes, and b_hashes!) */
        size_t t_raw_n = tl > 0 ? tokenize_hashes_buf(items[i].title, tl, raw_toks, 48, 0) : 0;
        size_t s_raw_n = (sl > 0 && t_raw_n < 180)
                             ? tokenize_hashes_buf(items[i].snippet, sl, raw_toks + t_raw_n, 180 - t_raw_n, 0)
                             : 0;
        size_t comb_n = t_raw_n + s_raw_n;

        uint64_t fp = 0ULL;
        if (comb_n > 0) {
            fp = simhash64_from_hashes(raw_toks, comb_n);
        } else {
            size_t fb = tl > 0 ? tokenize_hashes_buf(items[i].title, tl, raw_toks, 32, 1) : 0;
            if (sl > 0 && fb < 64) fb += tokenize_hashes_buf(items[i].snippet, sl, raw_toks + fb, 64 - fb, 1);
            fp = simhash64_from_hashes(raw_toks, fb);
        }

        uint64_t dom_h = items[i].domain_len > 0 ? fnv1a_64(items[i].domain, items[i].domain_len) : 0ULL;
        uint32_t dom_h32 = (uint32_t)(dom_h ^ (dom_h >> 32));
        items[i].domain_hash = dom_h;
        items[i].fp = fp;

        uint64_t t_bloom = 0ULL, b_bloom0 = 0ULL, b_bloom1 = 0ULL;
        int t_cnt = dedup_sort_hashes_64(raw_toks, t_raw_n, items[i].t_hashes, 24, &t_bloom);
        size_t b_raw_n = comb_n > 112 ? 112 : comb_n;
        int b_cnt = dedup_sort_hashes_128(raw_toks, b_raw_n, items[i].b_hashes, 56, &b_bloom0, &b_bloom1);
        items[i].t_cnt = t_cnt;
        items[i].b_cnt = b_cnt;

        int matched_lead = -1;
        int matched_h = 64;
        double matched_sim = 0.0;
        int matched_same = 0;

        /* L1d-resident SoA scan over 40-byte CanonHot headers (rejects >99% of non-dups in ~5 cycles!) */
        for (int c = 0; c < canon_n; c++) {
            const CanonHot *ch = &canon[c];
            int hdist = hamming_dist64(fp, ch->fp);
            int cb = (int)ch->b_cnt;
            int ct = (int)ch->t_cnt;
            int same_dom = (items[i].domain_len > 0 && dom_h32 == ch->dom_hash32 &&
                            items[i].domain_len == items[ch->idx].domain_len &&
                            dom_h == items[ch->idx].domain_hash &&
                            ascii_strncasecmp(items[i].domain, items[ch->idx].domain, items[i].domain_len) == 0);
            int min_t = t_cnt < ct ? t_cnt : ct;
            int min_b = b_cnt < cb ? b_cnt : cb;

            double b_jacc = 0.0;
            double t_jacc = 0.0;
            int is_dup = 0;

            if (same_dom) {
                if (hdist <= 3 && b_cnt > 0 && cb > 0) {
                    int bmax = __builtin_popcountll(b_bloom0 & ch->b_bloom0) +
                               __builtin_popcountll(b_bloom1 & ch->b_bloom1);
                    if (bmax > min_b) bmax = min_b;
                    if ((double)bmax >= 0.72 * (double)(b_cnt + cb - bmax)) {
                        b_jacc = merge_jaccard_sorted(items[i].b_hashes, b_cnt, items[ch->idx].b_hashes, cb);
                        if (b_jacc >= 0.72) is_dup = 1;
                    }
                }
                if (!is_dup && min_t >= 4) {
                    int tmax = __builtin_popcountll(t_bloom & ch->t_bloom);
                    if (tmax > min_t) tmax = min_t;
                    if ((double)tmax >= 0.88 * (double)(t_cnt + ct - tmax)) {
                        t_jacc = merge_jaccard_sorted(items[i].t_hashes, t_cnt, items[ch->idx].t_hashes, ct);
                        if (t_jacc >= 0.88) is_dup = 1;
                    }
                }
            } else {
                double need_b = (hdist <= max_hamming && min_b >= 5) ? 0.28 : (min_b >= 6 ? min_jaccard : 2.0);
                if (need_b <= 1.0) {
                    int bmax = __builtin_popcountll(b_bloom0 & ch->b_bloom0) +
                               __builtin_popcountll(b_bloom1 & ch->b_bloom1);
                    if (bmax > min_b) bmax = min_b;
                    if (bmax > 0 && (double)bmax >= need_b * (double)(b_cnt + cb - bmax)) {
                        b_jacc = merge_jaccard_sorted(items[i].b_hashes, b_cnt, items[ch->idx].b_hashes, cb);
                        if ((hdist <= max_hamming && b_jacc >= 0.28 && min_b >= 5) ||
                            (b_jacc >= min_jaccard && min_b >= 6)) {
                            is_dup = 1;
                        }
                    }
                }
                if (!is_dup && min_t >= 4) {
                    int tmax = __builtin_popcountll(t_bloom & ch->t_bloom);
                    if (tmax > min_t) tmax = min_t;
                    if ((double)tmax >= 0.72 * (double)(t_cnt + ct - tmax)) {
                        t_jacc = merge_jaccard_sorted(items[i].t_hashes, t_cnt, items[ch->idx].t_hashes, ct);
                        if (t_jacc >= 0.72) is_dup = 1;
                    }
                }
            }
            if (is_dup) {
                int lead = ch->idx;
                if (t_jacc == 0.0 && min_t > 0) {
                    int tmax = __builtin_popcountll(t_bloom & ch->t_bloom);
                    if (tmax > min_t) tmax = min_t;
                    if ((double)tmax > b_jacc * (double)(t_cnt + ct - tmax)) {
                        t_jacc = merge_jaccard_sorted(items[i].t_hashes, t_cnt, items[lead].t_hashes, ct);
                    }
                }
                matched_lead = lead;
                matched_h = hdist;
                matched_sim = b_jacc > t_jacc ? b_jacc : t_jacc;
                matched_same = same_dom;
                break;
            }
        }

        if (matched_lead >= 0) {
            items[i].dup_of = matched_lead;
            items[i].dup_hamming = matched_h;
            items[i].dup_sim = matched_sim;
            items[i].same_dom_dup = matched_same;
            collapsed++;
        } else {
            CanonHot *dst = &canon[canon_n++];
            dst->fp = fp;
            dst->b_bloom0 = b_bloom0;
            dst->b_bloom1 = b_bloom1;
            dst->t_bloom = t_bloom;
            dst->dom_hash32 = dom_h32;
            dst->b_cnt = (uint16_t)b_cnt;
            dst->t_cnt = (uint16_t)t_cnt;
            dst->idx = (int)i;
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *out = PyDict_New();
    PyObject *o_canon = PyList_New((Py_ssize_t)canon_n);
    PyObject *o_clusters = PyDict_New();
    PyObject *o_hashes = PyList_New(n);

    for (int c = 0; c < canon_n; c++) {
        PyList_SetItem(o_canon, (Py_ssize_t)c, PyLong_FromLong(canon[c].idx));
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        char hexbuf[17];
        u64_to_hex16(items[i].fp, hexbuf);
        PyList_SetItem(o_hashes, i, PyUnicode_FromStringAndSize(hexbuf, 16));

        if (items[i].dup_of >= 0) {
            PyObject *k = PyLong_FromLong(items[i].dup_of);
            PyObject *lst = PyDict_GetItem(o_clusters, k);
            if (!lst) {
                lst = PyList_New(0);
                PyDict_SetItem(o_clusters, k, lst);
                Py_DECREF(lst);
                lst = PyDict_GetItem(o_clusters, k);
            }
            Py_DECREF(k);
            if (lst && PyList_Size(lst) < 6) {
                PyObject *entry = PyDict_New();
                PyObject *oi = PyLong_FromLong((long)i);
                PyObject *oh = PyLong_FromLong(items[i].dup_hamming);
                PyObject *os = PyFloat_FromDouble(floor(items[i].dup_sim * 1000.0 + 0.5) / 1000.0);
                PyObject *od = PyBool_FromLong(items[i].same_dom_dup);
                PyDict_SetItem(entry, g_keys.index, oi); Py_DECREF(oi);
                PyDict_SetItem(entry, g_keys.hamming, oh); Py_DECREF(oh);
                PyDict_SetItem(entry, g_keys.similarity, os); Py_DECREF(os);
                PyDict_SetItem(entry, g_keys.same_domain, od); Py_DECREF(od);
                PyList_Append(lst, entry);
                Py_DECREF(entry);
            }
        }
    }

    PyObject *o_col = PyLong_FromLong(collapsed);
    PyDict_SetItemString(out, "canonical_indices", o_canon); Py_DECREF(o_canon);
    PyDict_SetItemString(out, "clusters", o_clusters); Py_DECREF(o_clusters);
    PyDict_SetItemString(out, "simhashes", o_hashes); Py_DECREF(o_hashes);
    PyDict_SetItemString(out, "duplicates_collapsed", o_col); Py_DECREF(o_col);

    free(canon);
    free(items);
    return out;
}

/* ---------- Python Binding: rerank_embeddings(query_vec, doc_vecs, lexical_scores=None, alpha=0.55, top_k=0) ---------- */
typedef struct {
    int index;
    float cosine;
    float hybrid;
} EmbedRankRow;

static int cmp_embed_row_desc(const void *a, const void *b) {
    const EmbedRankRow *ra = (const EmbedRankRow *)a;
    const EmbedRankRow *rb = (const EmbedRankRow *)b;
    if (rb->hybrid > ra->hybrid) return 1;
    if (rb->hybrid < ra->hybrid) return -1;
    return ra->index - rb->index;
}

static inline int embed_row_better(const EmbedRankRow *a, const EmbedRankRow *b) {
    if (a->hybrid != b->hybrid) return a->hybrid > b->hybrid;
    return a->index < b->index;
}

typedef struct {
    const float *qvec;
    const float *dmat;
    const float *lex;
    EmbedRankRow *rows;
    Py_ssize_t start;
    Py_ssize_t end;
    size_t dim;
    float inv_q;
    float fa;
    int has_lex;
} EmbedWorkerArg;

static void *embed_worker_fn(void *vp) {
    const EmbedWorkerArg *w = (const EmbedWorkerArg *)vp;
    const float *qvec = w->qvec;
    const float *dmat = w->dmat;
    const float *lex = w->lex;
    EmbedRankRow *rows = w->rows;
    size_t dim = w->dim;
    float inv_q = w->inv_q;
    float fa = w->fa;
    int has_lex = w->has_lex;
    DotNormFn kernel = g_dot_norm_fn;
    DotNorm4Fn kernel4 = g_dot_norm4_fn;

    Py_ssize_t i = w->start;
    for (; i + 3 < w->end; i += 4) {
        const float *dv0 = dmat + (size_t)(i + 0) * dim;
        const float *dv1 = dmat + (size_t)(i + 1) * dim;
        const float *dv2 = dmat + (size_t)(i + 2) * dim;
        const float *dv3 = dmat + (size_t)(i + 3) * dim;
        float dots[4], nbs[4];
        kernel4(qvec, dv0, dv1, dv2, dv3, dim, dots, nbs);
        for (int r = 0; r < 4; r++) {
            Py_ssize_t idx = i + r;
            float dnorm = sqrtf(nbs[r]);
            float cos_sim = (inv_q > 0.0f && dnorm > 1e-8f) ? (dots[r] * inv_q / dnorm) : 0.0f;
            if (cos_sim > 1.0f) cos_sim = 1.0f;
            if (cos_sim < -1.0f) cos_sim = -1.0f;
            float pos_cos = cos_sim > 0.0f ? cos_sim : 0.0f;
            rows[idx].index = (int)idx;
            rows[idx].cosine = cos_sim;
            rows[idx].hybrid = has_lex ? (fa * pos_cos + (1.0f - fa) * lex[idx]) : cos_sim;
        }
    }
    for (; i < w->end; i++) {
        const float *dv = dmat + (size_t)i * dim;
        float dot = 0.0f, dnorm_sq = 0.0f;
        kernel(qvec, dv, dim, &dot, &dnorm_sq);
        float dnorm = sqrtf(dnorm_sq);
        float cos_sim = (inv_q > 0.0f && dnorm > 1e-8f) ? (dot * inv_q / dnorm) : 0.0f;
        if (cos_sim > 1.0f) cos_sim = 1.0f;
        if (cos_sim < -1.0f) cos_sim = -1.0f;
        float pos_cos = cos_sim > 0.0f ? cos_sim : 0.0f;
        rows[i].index = (int)i;
        rows[i].cosine = cos_sim;
        rows[i].hybrid = has_lex ? (fa * pos_cos + (1.0f - fa) * lex[i]) : cos_sim;
    }
    return NULL;
}

static void embed_select_topk(EmbedRankRow *rows, Py_ssize_t n, Py_ssize_t k) {
    /* O(N log K) min-heap keeps the K best rows in rows[0..k), then sorts only K rows */
    for (Py_ssize_t p = (k >> 1) - 1; p >= 0; p--) {
        Py_ssize_t cur = p;
        for (;;) {
            Py_ssize_t l = (cur << 1) + 1, r = l + 1, worst = cur;
            if (l < k && embed_row_better(&rows[worst], &rows[l])) worst = l;
            if (r < k && embed_row_better(&rows[worst], &rows[r])) worst = r;
            if (worst == cur) break;
            EmbedRankRow tmp = rows[cur]; rows[cur] = rows[worst]; rows[worst] = tmp;
            cur = worst;
        }
    }
    for (Py_ssize_t i = k; i < n; i++) {
        if (embed_row_better(&rows[i], &rows[0])) {
            rows[0] = rows[i];
            Py_ssize_t cur = 0;
            for (;;) {
                Py_ssize_t l = (cur << 1) + 1, r = l + 1, worst = cur;
                if (l < k && embed_row_better(&rows[worst], &rows[l])) worst = l;
                if (r < k && embed_row_better(&rows[worst], &rows[r])) worst = r;
                if (worst == cur) break;
                EmbedRankRow tmp = rows[cur]; rows[cur] = rows[worst]; rows[worst] = tmp;
                cur = worst;
            }
        }
    }
    qsort(rows, (size_t)k, sizeof(EmbedRankRow), cmp_embed_row_desc);
}

static int unpack_float_seq(PyObject *seq, float *dst, Py_ssize_t dim) {
    if (PyList_Check(seq)) {
        Py_ssize_t dl = PyList_Size(seq);
        if (dl > dim) dl = dim;
        for (Py_ssize_t k = 0; k < dl; k++) {
            PyObject *v = PyList_GetItem(seq, k); /* borrowed ref: zero INCREF/DECREF */
            double dv = PyFloat_AsDouble(v);
            if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); dv = 0.0; }
            dst[k] = (float)dv;
        }
        if (dl < dim) memset(dst + dl, 0, (size_t)(dim - dl) * sizeof(float));
        return 1;
    }
    if (PyTuple_Check(seq)) {
        Py_ssize_t dl = PyTuple_Size(seq);
        if (dl > dim) dl = dim;
        for (Py_ssize_t k = 0; k < dl; k++) {
            PyObject *v = PyTuple_GetItem(seq, k); /* borrowed ref */
            double dv = PyFloat_AsDouble(v);
            if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); dv = 0.0; }
            dst[k] = (float)dv;
        }
        if (dl < dim) memset(dst + dl, 0, (size_t)(dim - dl) * sizeof(float));
        return 1;
    }
    if (PyObject_CheckBuffer(seq)) {
        Py_buffer vb;
        if (PyObject_GetBuffer(seq, &vb, PyBUF_SIMPLE) == 0) {
            Py_ssize_t nf = vb.len / (Py_ssize_t)sizeof(float);
            if (nf > dim) nf = dim;
            if (nf > 0) memcpy(dst, vb.buf, (size_t)nf * sizeof(float));
            if (nf < dim) memset(dst + nf, 0, (size_t)(dim - nf) * sizeof(float));
            PyBuffer_Release(&vb);
            return 1;
        }
        PyErr_Clear();
    }
    if (PySequence_Check(seq)) {
        Py_ssize_t dl = PySequence_Size(seq);
        if (dl > dim) dl = dim;
        for (Py_ssize_t k = 0; k < dl; k++) {
            PyObject *v = PySequence_GetItem(seq, k);
            if (v) {
                double dv = PyFloat_AsDouble(v);
                if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); dv = 0.0; }
                dst[k] = (float)dv;
                Py_DECREF(v);
            }
        }
        if (dl < dim) memset(dst + dl, 0, (size_t)(dim - dl) * sizeof(float));
        return 1;
    }
    memset(dst, 0, (size_t)dim * sizeof(float));
    return 0;
}

static PyObject *py_rerank_embeddings(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *q_obj = NULL;
    PyObject *docs_obj = NULL;
    PyObject *lex_obj = Py_None;
    double alpha = 0.55;
    int top_k = 0;
    if (!PyArg_ParseTuple(args, "OO|Odi", &q_obj, &docs_obj, &lex_obj, &alpha, &top_k)) return NULL;
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0) alpha = 1.0;

    /* Zero-copy float32 buffer fast path for query_vec */
    Py_buffer q_buf;
    int q_is_buf = 0;
    const float *qvec = NULL;
    float *qvec_alloc = NULL;
    Py_ssize_t dim = 0;

    if (PyObject_CheckBuffer(q_obj) && PyObject_GetBuffer(q_obj, &q_buf, PyBUF_SIMPLE) == 0) {
        if (q_buf.len >= (Py_ssize_t)sizeof(float) && (q_buf.len % (Py_ssize_t)sizeof(float)) == 0) {
            q_is_buf = 1;
            dim = q_buf.len / (Py_ssize_t)sizeof(float);
            qvec = (const float *)q_buf.buf;
        } else {
            PyBuffer_Release(&q_buf);
        }
    } else {
        PyErr_Clear();
    }
    if (!q_is_buf) {
        if (!PySequence_Check(q_obj)) {
            PyErr_SetString(PyExc_TypeError, "query_vec must be a sequence or float32 buffer");
            return NULL;
        }
        dim = PySequence_Size(q_obj);
        if (dim <= 0) return PyList_New(0);
        qvec_alloc = (float *)malloc((size_t)dim * sizeof(float));
        if (!qvec_alloc) return PyErr_NoMemory();
        unpack_float_seq(q_obj, qvec_alloc, dim);
        qvec = qvec_alloc;
    }

    /* Zero-copy contiguous float32 matrix buffer fast path OR list of sequences/buffers */
    Py_buffer d_buf;
    int d_is_buf = 0;
    const float *dmat = NULL;
    float *dmat_alloc = NULL;
    Py_ssize_t n_docs = 0;

    if (!PyList_Check(docs_obj) && PyObject_CheckBuffer(docs_obj) &&
        PyObject_GetBuffer(docs_obj, &d_buf, PyBUF_SIMPLE) == 0) {
        Py_ssize_t row_bytes = dim * (Py_ssize_t)sizeof(float);
        if (row_bytes > 0 && d_buf.len >= row_bytes && (d_buf.len % row_bytes) == 0) {
            d_is_buf = 1;
            n_docs = d_buf.len / row_bytes;
            dmat = (const float *)d_buf.buf;
        } else {
            PyBuffer_Release(&d_buf);
        }
    } else if (!PyList_Check(docs_obj)) {
        PyErr_Clear();
    }

    if (!d_is_buf) {
        if (!PyList_Check(docs_obj)) {
            if (q_is_buf) PyBuffer_Release(&q_buf);
            free(qvec_alloc);
            PyErr_SetString(PyExc_TypeError, "doc_vecs must be a list or contiguous float32 buffer");
            return NULL;
        }
        n_docs = PyList_Size(docs_obj);
        if (n_docs <= 0) {
            if (q_is_buf) PyBuffer_Release(&q_buf);
            free(qvec_alloc);
            return PyList_New(0);
        }
        dmat_alloc = (float *)malloc((size_t)n_docs * (size_t)dim * sizeof(float));
        if (!dmat_alloc) {
            if (q_is_buf) PyBuffer_Release(&q_buf);
            free(qvec_alloc);
            return PyErr_NoMemory();
        }
        for (Py_ssize_t i = 0; i < n_docs; i++) {
            PyObject *dseq = PyList_GetItem(docs_obj, i);
            unpack_float_seq(dseq, dmat_alloc + (size_t)i * (size_t)dim, dim);
        }
        dmat = dmat_alloc;
    }

    float *lex = (float *)malloc((size_t)n_docs * sizeof(float));
    EmbedRankRow *rows = (EmbedRankRow *)malloc((size_t)n_docs * sizeof(EmbedRankRow));
    if (!lex || !rows) {
        if (q_is_buf) PyBuffer_Release(&q_buf);
        if (d_is_buf) PyBuffer_Release(&d_buf);
        free(qvec_alloc); free(dmat_alloc); free(lex); free(rows);
        return PyErr_NoMemory();
    }

    int has_lex = (lex_obj != Py_None && PySequence_Check(lex_obj) && PySequence_Size(lex_obj) == n_docs);
    if (has_lex) {
        unpack_float_seq(lex_obj, lex, n_docs);
    }

    Py_BEGIN_ALLOW_THREADS
    float qdot = 0.0f, qnorm_sq = 0.0f;
    g_dot_norm_fn(qvec, qvec, (size_t)dim, &qdot, &qnorm_sq);
    float qnorm = sqrtf(qnorm_sq);
    float inv_q = qnorm > 1e-8f ? (1.0f / qnorm) : 0.0f;
    float fa = (float)alpha;

    int n_threads = 1;
    if (n_docs >= 512 && (size_t)n_docs * (size_t)dim >= 1500000u) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 4) ncpu = 4;
        if (ncpu > 1) n_threads = (int)ncpu;
    }

    if (n_threads <= 1) {
        EmbedWorkerArg w = {qvec, dmat, lex, rows, 0, n_docs, (size_t)dim, inv_q, fa, has_lex};
        embed_worker_fn(&w);
    } else {
        pthread_t th[4];
        EmbedWorkerArg args_arr[4];
        Py_ssize_t chunk = (n_docs + n_threads - 1) / n_threads;
        int spawned = 0;
        for (int t = 0; t < n_threads; t++) {
            Py_ssize_t s = (Py_ssize_t)t * chunk;
            Py_ssize_t e = s + chunk;
            if (e > n_docs) e = n_docs;
            args_arr[t] = (EmbedWorkerArg){qvec, dmat, lex, rows, s, e, (size_t)dim, inv_q, fa, has_lex};
            if (t > 0 && s < e) {
                if (pthread_create(&th[t], NULL, embed_worker_fn, &args_arr[t]) == 0) {
                    spawned |= (1 << t);
                } else {
                    embed_worker_fn(&args_arr[t]);
                }
            }
        }
        if (args_arr[0].start < args_arr[0].end) embed_worker_fn(&args_arr[0]);
        for (int t = 1; t < n_threads; t++) {
            if (spawned & (1 << t)) pthread_join(th[t], NULL);
        }
    }

    if (top_k > 0 && top_k < n_docs && (Py_ssize_t)top_k * 8 < n_docs) {
        embed_select_topk(rows, n_docs, (Py_ssize_t)top_k);
    } else {
        qsort(rows, (size_t)n_docs, sizeof(EmbedRankRow), cmp_embed_row_desc);
    }
    Py_END_ALLOW_THREADS

    if (q_is_buf) PyBuffer_Release(&q_buf);
    if (d_is_buf) PyBuffer_Release(&d_buf);

    Py_ssize_t out_n = (top_k > 0 && top_k < n_docs) ? (Py_ssize_t)top_k : n_docs;
    PyObject *out = PyList_New(out_n);
    for (Py_ssize_t j = 0; j < out_n; j++) {
        PyObject *r = PyDict_New();
        PyObject *oi = PyLong_FromLong(rows[j].index);
        PyObject *oc = PyFloat_FromDouble(floor((double)rows[j].cosine * 10000.0 + 0.5) / 10000.0);
        PyObject *oh = PyFloat_FromDouble(floor((double)rows[j].hybrid * 10000.0 + 0.5) / 10000.0);
        PyDict_SetItem(r, g_keys.index, oi); Py_DECREF(oi);
        PyDict_SetItem(r, g_keys.cosine, oc); Py_DECREF(oc);
        PyDict_SetItem(r, g_keys.hybrid_score, oh); Py_DECREF(oh);
        PyList_SetItem(out, j, r);
    }

    free(qvec_alloc); free(dmat_alloc); free(lex); free(rows);
    return out;
}

/* ---------- Zero-Cost C99 512-dim Subword + Bilingual Semantic Hash Vector Reranker ---------- */
#define SEM_DIM 512

static void build_sem_hash_vec(const char *text, size_t len, float *vec, float weight_scale, int expand_xling) {
    if (!text || len == 0) return;
    /* 1. Zero-heap stack token + bigram hashing */
    uint64_t hashes[160];
    size_t hcnt = tokenize_hashes_buf(text, len, hashes, 160, 0);
    for (size_t i = 0; i < hcnt; i++) {
        uint64_t h = hashes[i];
        uint32_t idx = (uint32_t)(h & (SEM_DIM - 1));
        float sign = ((h >> 12) & 1ULL) ? 1.0f : -1.0f;
        vec[idx] += sign * 2.2f * weight_scale;

        if (i + 1 < hcnt) {
            uint64_t bh = bigram_hash(hashes[i], hashes[i + 1]);
            uint32_t bidx = (uint32_t)(bh & (SEM_DIM - 1));
            float bsign = ((bh >> 13) & 1ULL) ? 1.0f : -1.0f;
            vec[bidx] += bsign * 2.5f * weight_scale;
        }
    }

    if (expand_xling) {
        uint64_t xl[24];
        size_t xln = collect_xling_query_hashes(text, len, xl, 24);
        for (size_t i = 0; i < xln; i++) {
            uint32_t idx = (uint32_t)(xl[i] & (SEM_DIM - 1));
            float sign = ((xl[i] >> 12) & 1ULL) ? 1.0f : -1.0f;
            vec[idx] += sign * 1.6f * weight_scale;
        }
    }

    /* 2. Character 3-grams & 4-grams (morphological + compound subword semantics) */
    char clean[512];
    size_t clen = 0;
    size_t lim = len > 500 ? 500 : len;
    int prev_sp = 1;
    for (size_t i = 0; i < lim && clen < 510; i++) {
        unsigned char c = g_lower_lut[(unsigned char)text[i]];
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            clean[clen++] = (char)c;
            prev_sp = 0;
        } else if (!prev_sp) {
            clean[clen++] = ' ';
            prev_sp = 1;
        }
    }
    for (size_t i = 0; i + 2 < clen; i++) {
        uint64_t h3 = fnv1a_64(clean + i, 3);
        uint32_t idx3 = (uint32_t)(h3 & (SEM_DIM - 1));
        float s3 = ((h3 >> 15) & 1ULL) ? 1.0f : -1.0f;
        vec[idx3] += s3 * 0.75f * weight_scale;
        if (i + 3 < clen) {
            uint64_t h4 = (h3 ^ (uint64_t)(unsigned char)clean[i + 3]) * 1099511628211ULL;
            uint32_t idx4 = (uint32_t)(h4 & (SEM_DIM - 1));
            float s4 = ((h4 >> 16) & 1ULL) ? 1.0f : -1.0f;
            vec[idx4] += s4 * 0.95f * weight_scale;
        }
    }
}

typedef struct {
    const char *title;
    size_t title_len;
    const char *snippet;
    size_t snippet_len;
    float base_score;
    float sem_sim;
    float blended;
} SemDoc;

static PyObject *py_semantic_hash_rerank(PyObject *self, PyObject *args) {
    (void)self;
    const char *query = NULL;
    Py_ssize_t qlen = 0;
    PyObject *doc_list = NULL;
    double alpha = 0.25;
    if (!PyArg_ParseTuple(args, "s#O|d", &query, &qlen, &doc_list, &alpha)) return NULL;
    if (!PyList_Check(doc_list)) {
        PyErr_SetString(PyExc_TypeError, "docs must be a list of dicts");
        return NULL;
    }
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0) alpha = 1.0;

    Py_ssize_t n = PyList_Size(doc_list);
    if (n == 0) return PyList_New(0);

    SemDoc *items = (SemDoc *)calloc((size_t)n, sizeof(SemDoc));
    if (!items) return PyErr_NoMemory();
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *obj = PyList_GetItem(doc_list, i);
        if (PyDict_Check(obj)) {
            items[i].title = borrow_dict_str_k(obj, g_keys.title, &items[i].title_len);
            items[i].snippet = borrow_dict_str_k(obj, g_keys.snippet, &items[i].snippet_len);
            items[i].base_score = (float)get_dict_double_k(obj, g_keys.score, 0.5);
        }
    }

    Py_BEGIN_ALLOW_THREADS
    float qvec[SEM_DIM];
    float dvec[SEM_DIM];
    memset(qvec, 0, sizeof(qvec));
    build_sem_hash_vec(query, (size_t)qlen, qvec, 1.0f, 1);

    float qdot = 0.0f, qnorm_sq = 0.0f;
    g_dot_norm_fn(qvec, qvec, SEM_DIM, &qdot, &qnorm_sq);
    float qnorm = sqrtf(qnorm_sq);
    float inv_q = qnorm > 1e-8f ? (1.0f / qnorm) : 0.0f;
    DotNormFn kernel = g_dot_norm_fn;

    float fa = (float)alpha;
    for (Py_ssize_t i = 0; i < n; i++) {
        memset(dvec, 0, sizeof(dvec));
        build_sem_hash_vec(items[i].title, items[i].title_len, dvec, 1.6f, 0);
        build_sem_hash_vec(items[i].snippet, items[i].snippet_len, dvec, 1.0f, 0);
        float dot = 0.0f, dnorm_sq = 0.0f;
        kernel(qvec, dvec, SEM_DIM, &dot, &dnorm_sq);
        float dnorm = sqrtf(dnorm_sq);
        float sim = (inv_q > 0.0f && dnorm > 1e-8f) ? (dot * inv_q / dnorm) : 0.0f;
        if (sim > 1.0f) sim = 1.0f;
        if (sim < 0.0f) sim = 0.0f;
        items[i].sem_sim = sim;
        float b = (1.0f - fa) * items[i].base_score + fa * (0.25f + 0.75f * sim);
        if (b > 0.995f) b = 0.995f;
        items[i].blended = b;
    }
    Py_END_ALLOW_THREADS

    PyObject *out = PyList_New(n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *row = PyDict_New();
        PyObject *oi = PyLong_FromLong((long)i);
        PyObject *os = PyFloat_FromDouble(floor((double)items[i].sem_sim * 1000.0 + 0.5) / 1000.0);
        PyObject *ob = PyFloat_FromDouble(floor((double)items[i].blended * 1000.0 + 0.5) / 1000.0);
        PyDict_SetItem(row, g_keys.index, oi); Py_DECREF(oi);
        PyDict_SetItemString(row, "semantic_sim", os); Py_DECREF(os);
        PyDict_SetItemString(row, "blended_score", ob); Py_DECREF(ob);
        PyList_SetItem(out, i, row);
    }
    free(items);
    return out;
}

/* ---------- Python Binding: filter_operators(docs, exact_phrases, excluded_terms, required_ext="") ---------- */
typedef struct {
    const char *s;
    size_t len;
} StrView;

typedef struct {
    const char *title;
    size_t title_len;
    const char *snippet;
    size_t snippet_len;
    const char *url;
    size_t url_len;
    int kept;
    int ext_matched;
} OpDoc;

static PyObject *py_filter_operators(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *doc_list = NULL;
    PyObject *exact_list = NULL;
    PyObject *excl_list = NULL;
    const char *req_ext = "";
    Py_ssize_t req_ext_len = 0;
    if (!PyArg_ParseTuple(args, "OOO|s#", &doc_list, &exact_list, &excl_list, &req_ext, &req_ext_len)) {
        return NULL;
    }
    if (!PyList_Check(doc_list) || !PyList_Check(exact_list) || !PyList_Check(excl_list)) {
        PyErr_SetString(PyExc_TypeError, "docs, exact_phrases, and excluded_terms must be lists");
        return NULL;
    }

    Py_ssize_t n = PyList_Size(doc_list);
    Py_ssize_t n_exact = PyList_Size(exact_list);
    Py_ssize_t n_excl = PyList_Size(excl_list);
    if (n_exact > 16) n_exact = 16;
    if (n_excl > 24) n_excl = 24;

    StrView exacts[16];
    StrView excls[24];
    int ex_cnt = 0, no_cnt = 0;

    for (Py_ssize_t i = 0; i < n_exact; i++) {
        PyObject *o = PyList_GetItem(exact_list, i);
        if (o && PyUnicode_Check(o)) {
            Py_ssize_t sl = 0;
            const char *sp = PyUnicode_AsUTF8AndSize(o, &sl);
            if (sp && sl > 0) { exacts[ex_cnt].s = sp; exacts[ex_cnt].len = (size_t)sl; ex_cnt++; }
        }
    }
    for (Py_ssize_t i = 0; i < n_excl; i++) {
        PyObject *o = PyList_GetItem(excl_list, i);
        if (o && PyUnicode_Check(o)) {
            Py_ssize_t sl = 0;
            const char *sp = PyUnicode_AsUTF8AndSize(o, &sl);
            if (sp && sl > 0) { excls[no_cnt].s = sp; excls[no_cnt].len = (size_t)sl; no_cnt++; }
        }
    }

    OpDoc *items = (OpDoc *)calloc((size_t)(n > 0 ? n : 1), sizeof(OpDoc));
    if (!items) return PyErr_NoMemory();
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *obj = PyList_GetItem(doc_list, i);
        if (PyDict_Check(obj)) {
            items[i].title = borrow_dict_str_k(obj, g_keys.title, &items[i].title_len);
            items[i].snippet = borrow_dict_str_k(obj, g_keys.snippet, &items[i].snippet_len);
            items[i].url = borrow_dict_str_k(obj, g_keys.url, &items[i].url_len);
        }
    }

    char dot_ext[24];
    size_t dot_ext_len = 0;
    if (req_ext_len > 0 && req_ext_len < 16) {
        dot_ext[0] = '.';
        for (Py_ssize_t k = 0; k < req_ext_len; k++) {
            dot_ext[k + 1] = (char)g_lower_lut[(unsigned char)req_ext[k]];
        }
        dot_ext_len = (size_t)req_ext_len + 1;
        dot_ext[dot_ext_len] = '\0';
    }

    int filtered_cnt = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) {
        int ok = 1;
        for (int e = 0; e < ex_cnt; e++) {
            if (!contains_ci(items[i].title, items[i].title_len, exacts[e].s, exacts[e].len) &&
                !contains_ci(items[i].snippet, items[i].snippet_len, exacts[e].s, exacts[e].len) &&
                !contains_ci(items[i].url, items[i].url_len, exacts[e].s, exacts[e].len)) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            for (int x = 0; x < no_cnt; x++) {
                if (contains_ci(items[i].title, items[i].title_len, excls[x].s, excls[x].len) ||
                    contains_ci(items[i].snippet, items[i].snippet_len, excls[x].s, excls[x].len) ||
                    contains_ci(items[i].url, items[i].url_len, excls[x].s, excls[x].len)) {
                    ok = 0;
                    break;
                }
            }
        }
        items[i].kept = ok;
        if (!ok) filtered_cnt++;
        if (ok && dot_ext_len > 1) {
            if (contains_ci(items[i].url, items[i].url_len, dot_ext, dot_ext_len) ||
                contains_ci(items[i].title, items[i].title_len, req_ext, (size_t)req_ext_len)) {
                items[i].ext_matched = 1;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *out = PyDict_New();
    PyObject *o_kept = PyList_New(0);
    PyObject *o_ext = PyList_New(0);
    for (Py_ssize_t i = 0; i < n; i++) {
        if (items[i].kept) {
            PyObject *num = PyLong_FromLong((long)i);
            PyList_Append(o_kept, num);
            if (items[i].ext_matched) PyList_Append(o_ext, num);
            Py_DECREF(num);
        }
    }
    PyObject *o_fc = PyLong_FromLong(filtered_cnt);
    PyDict_SetItemString(out, "kept_indices", o_kept); Py_DECREF(o_kept);
    PyDict_SetItemString(out, "ext_matched_indices", o_ext); Py_DECREF(o_ext);
    PyDict_SetItemString(out, "filtered_count", o_fc); Py_DECREF(o_fc);
    free(items);
    return out;
}

/* ---------- Python Binding: info() ---------- */
static PyObject *py_info(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    PyObject *d = PyDict_New();
    PyObject *v;
    v = PyUnicode_FromString("7.2.0-c-abi3"); PyDict_SetItemString(d, "version", v); Py_DECREF(v);
    v = PyUnicode_FromString("C99 + CPython Stable ABI (abi3, Python 3.11+)"); PyDict_SetItemString(d, "runtime", v); Py_DECREF(v);
    v = PyUnicode_FromString("GCC -O3 (GIL-released, runtime SIMD dispatch)"); PyDict_SetItemString(d, "compiler", v); Py_DECREF(v);
    v = PyUnicode_FromString(g_simd_isa); PyDict_SetItemString(d, "simd_isa", v); Py_DECREF(v);
    v = PyBool_FromLong(1); PyDict_SetItemString(d, "native_c", v); Py_DECREF(v);
    return d;
}

static PyMethodDef ScoutCoreMethods[] = {
    {"tokenize", py_tokenize, METH_VARARGS, "Fast C tokenizer with stopword filtering and suffix stemming."},
    {"extract_html", py_extract_html, METH_VARARGS, "Single-pass C HTML readability, links, og:image, and Markdown extractor."},
    {"rank_results", py_rank_results, METH_VARARGS, "Okapi BM25F + bigram proximity + fuzzy/phonetic/cross-lingual + MMR diversity ranker in C."},
    {"simhash64", py_simhash64, METH_VARARGS, "Native C99 64-bit weighted unigram+bigram SimHash fingerprint."},
    {"cluster_near_duplicates", py_cluster_near_duplicates, METH_VARARGS, "Native C99 SimHash + Jaccard near-duplicate story clustering."},
    {"rerank_embeddings", py_rerank_embeddings, METH_VARARGS, "Native C99 SIMD float32 dense cosine similarity + hybrid lexical reranker (zero-copy buffer & list)."},
    {"semantic_hash_rerank", py_semantic_hash_rerank, METH_VARARGS, "Zero-cost C99 SIMD 512-dim subword + bilingual semantic hash cosine reranker."},
    {"filter_operators", py_filter_operators, METH_VARARGS, "Native C99 strict exact-phrase, negative-term, and filetype operator filter."},
    {"extractive_answer", py_extractive_answer, METH_VARARGS, "Fast C extractive cited answer synthesizer."},
    {"chunk_and_rank_docs", py_chunk_and_rank_docs, METH_VARARGS, "Heading-aware Markdown chunker and BM25+code ranker in C."},
    {"clean_mdx", py_clean_mdx, METH_VARARGS, "Native C MDX/JSX clutter stripper (frontmatter, ESM imports, JSX wrappers)."},
    {"extract_code_snippets", py_extract_code_snippets, METH_VARARGS, "Native C atomic code-snippet extractor and scorer (mode='code')."},
    {"structure_pdf_page", py_structure_pdf_page, METH_VARARGS, "Native C99 PDF span layout analyzer (2-col XY-cut, tables, headings, dehyphenation)."},
    {"extract_pdf_document_native", py_extract_pdf_document_native, METH_VARARGS, "Direct C99 <-> libpdfium.so GIL-released full PDF document extractor & table structurer."},
    {"synthesize_research_report", py_synthesize_research_report, METH_VARARGS, "Native C99 multi-section cited Deep Research report synthesizer."},
    {"extract_keywords", py_extract_keywords, METH_VARARGS, "Fast C weighted keyword extractor."},
    {"detect_language", py_detect_language, METH_VARARGS, "Fast C query language/region detector (en/id/intl)."},
    {"rerank_passages", py_rerank_passages, METH_VARARGS, "Single-pass O(N) two-pointer sliding-window full-page passage extractor and scorer in C."},
    {"info", py_info, METH_NOARGS, "Return native C extension runtime metadata."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef scoutcore_module = {
    PyModuleDef_HEAD_INIT,
    "_scoutcore",
    "ScoutSearch native CPython C extension core v7.2 (SIMD BM25F/Cosine/HTML, Direct PDFium FFI, O(N) Passage Rerank, Deep Research).",
    -1,
    ScoutCoreMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__scoutcore(void) {
    scoutcore_init_tables();
    scoutcore_init_keys();
    return PyModule_Create(&scoutcore_module);
}
