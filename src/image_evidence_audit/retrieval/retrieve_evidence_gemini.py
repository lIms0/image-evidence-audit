"""Collect web evidence using a grounded search backend and page snippets."""
import argparse, json, os, re, sys, time, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

from image_evidence_audit.retrieval.retrieval_helpers import (reject_reason, evidence_relevance_score, tokenize_for_overlap,
                                     dedup_evidence, get_domain)

_EXTRACT_LOCK = threading.Lock()
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
GEMINI_PROMPT = ("Use Google Search exactly once with the user's text verbatim as the query; do not rewrite it. "
                 "Then list up to 10 distinct search results you found, one per line, as '- <page title>: <one-sentence summary>'. "
                 "Output nothing else.")

def resolve_redirect(url, timeout=10):
    try:
        r = requests.head(url, allow_redirects=False, timeout=timeout, headers={"User-Agent": UA})
        loc = r.headers.get("location") or r.headers.get("Location")
        if loc:
            return loc
        r = requests.get(url, allow_redirects=True, timeout=timeout, headers={"User-Agent": UA}, stream=True)
        return r.url
    except Exception:
        return url


class GeminiSearch:
    def __init__(self, model, blocked, project, location):
        from google import genai
        from google.genai import types
        self.types = types
        self.c = genai.Client(vertexai=True, project=project, location=location)
        self.model = model
        gs = types.GoogleSearch(exclude_domains=blocked) if blocked else types.GoogleSearch()
        self.cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=gs)], temperature=0,
                                               system_instruction=GEMINI_PROMPT)

    def __call__(self, query):
        r = self.c.models.generate_content(model=self.model, contents=query, config=self.cfg)
        d = r.model_dump()
        u = d.get("usage_metadata") or {}
        cands = d.get("candidates") or [{}]
        gm = (cands[0] or {}).get("grounding_metadata") or {}
        qs = gm.get("web_search_queries") or []
        self.last_usage = dict(input=u.get("prompt_token_count"), output=u.get("candidates_token_count"), searches=len(qs))
        results = []
        for ch in gm.get("grounding_chunks") or []:
            w = (ch or {}).get("web") or {}
            if w.get("uri"):
                results.append(dict(url=resolve_redirect(w["uri"]), title="", page_age=None, source_domain=w.get("title")))
        err = None if results else ("no_grounding" if not qs else "no_chunks")
        return (" || ".join(qs) if qs else None), results, err


def page_text(url, timeout):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    if "html" not in r.headers.get("content-type", "html").lower():
        raise ValueError("non-html")
    html = r.text
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    try:
        import trafilatura
        with _EXTRACT_LOCK:
            text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    except Exception:
        text = ""
    if not text:
        text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
    return title, re.sub(r"\s+", " ", text).strip()


def best_window(text, query, win=60, stride=5, max_chars=400):
    words = text.split()
    if not words:
        return ""
    q = set(tokenize_for_overlap(query))
    best, best_i = -1, 0
    for i in range(0, max(1, len(words) - win + 1), stride):
        seg = set(tokenize_for_overlap(" ".join(words[i:i + win])))
        sc = len(q & seg)
        if sc > best:
            best, best_i = sc, i
    return " ".join(words[best_i:best_i + win])[:max_chars]


def build_item(res, query, query_type, used_q, timeout):
    title, snippet, fetch_err = res.get("title") or "", "", None
    try:
        ptitle, text = page_text(res["url"], timeout)
        title = title or ptitle
        snippet = best_window(text, query)
    except Exception as e:
        fetch_err = type(e).__name__
    item = dict(title=title, url=res["url"], snippet=snippet, source="llm_web_search", age=res.get("page_age"),
                query_type=query_type, query=query, search_query_used=used_q, fetch_error=fetch_err)
    if fetch_err or not snippet:
        item["reject_reason"] = f"fetch_failed:{fetch_err or 'empty'}"
        return item, False
    rr = reject_reason(item, query, min_overlap=2)
    if rr:
        item["reject_reason"] = rr
        return item, False
    sc, n, matched = evidence_relevance_score(query, title, snippet)
    item.update(relevance_score=round(sc, 4), keyword_overlap_count=n, matched_query_terms=matched)
    return item, True


def process_sample(row, search, a, pool):
    t0 = time.time()
    queries = (row.get("queries") or [])[:a.max_queries_per_sample]
    evidence, rejected, log = [], [], []
    for q in queries:
        query, qtype = q.get("query", ""), q.get("query_type", "")
        if not query:
            continue
        used, results, err = None, [], None
        for attempt in range(3):
            try:
                used, results, err = search(query); break
            except Exception as e:
                err = repr(e)[:200]; time.sleep(2 * (attempt + 1))
        log.append(dict(usage=getattr(search, "last_usage", None), query=query, query_type=qtype, search_query_used=used,
                        query_rewritten=(used is not None and used.strip() != query.strip()),
                        n_results=len(results), error=err))
        results = results[:a.max_results_per_query]
        futs = [pool.submit(build_item, r, query, qtype, used, a.fetch_timeout) for r in results]
        kept = []
        for f in futs:
            item, ok = f.result()
            (kept if ok else rejected).append(item)
        evidence += kept
    evidence = dedup_evidence(evidence)
    return {
        "id": row.get("id", row.get("sample_id")), "sample_id": row.get("sample_id"), "pair_id": row.get("pair_id"),
        "label": row.get("label"), "claim": row.get("claim"), "queries": queries,
        "evidence": evidence, "retrieved_evidence_count": len(evidence), "available_evidence_count": len(evidence),
        "retrieval_calls_for_cache": len(queries), "retrieval_backend": f"{a.backend}:{a.model}",
        "available_pool_name": f"{a.backend}_websearch_q4_k{a.max_results_per_query}",
        "search_log": log, "rejected_evidence_preview": rejected[:20], "rejected_evidence_count": len(rejected),
        "retrieval_latency_sec_for_cache": round(time.time() - t0, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini"], default="gemini")
    ap.add_argument("--model", default=None, help="Grounded Gemini model (default: gemini-3.5-flash)")
    ap.add_argument("--project", default=None, help="gemini: GCP project ID (fallback: GOOGLE_CLOUD_PROJECT in .env)")
    ap.add_argument("--location", default="global", help="gemini: Vertex region")
    ap.add_argument("--query_path", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--log_path", default=None)
    ap.add_argument("--max_queries_per_sample", type=int, default=4)
    ap.add_argument("--max_results_per_query", type=int, default=10)
    ap.add_argument("--blocked_domains", default="", help="Comma-separated; leave empty to block none")
    ap.add_argument("--workers", type=int, default=4, help="Number of concurrently processed samples")
    ap.add_argument("--fetch_workers", type=int, default=16)
    ap.add_argument("--fetch_timeout", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    if a.project is None: a.project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    a.model = a.model or "gemini-3.5-flash"
    blocked = [d.strip() for d in a.blocked_domains.split(",") if d.strip()]
    assert a.project, "--project or GOOGLE_CLOUD_PROJECT in .env is required"
    search = GeminiSearch(a.model, blocked, a.project, a.location)

    rows = [json.loads(l) for l in open(a.query_path, encoding="utf-8") if l.strip()]
    if a.limit: rows = rows[:a.limit]
    out = Path(a.out_path); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and out.exists():
        done = {str(json.loads(l).get("sample_id")) for l in open(out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if str(r.get("sample_id")) not in done]
    print(f"backend={a.backend} model={a.model} | total={len(rows)} done={len(done)} todo={len(todo)}", flush=True)

    lock = threading.Lock(); stats = Counter(); t0 = time.time()
    with open(out, "a" if a.resume else "w", encoding="utf-8") as fout, \
         ThreadPoolExecutor(a.fetch_workers) as pool, ThreadPoolExecutor(a.workers) as spool:
        futs = {spool.submit(process_sample, r, search, a, pool): r for r in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except Exception as e:
                stats["sample_error"] += 1; print("[ERR]", futs[f].get("sample_id"), repr(e)[:200], flush=True); continue
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            stats["samples"] += 1; stats["evidence"] += rec["retrieved_evidence_count"]
            stats["zero_evidence"] += rec["retrieved_evidence_count"] == 0
            stats["queries"] += len(rec["search_log"]); stats["rewritten"] += sum(x["query_rewritten"] for x in rec["search_log"])
            stats["search_errors"] += sum(bool(x["error"]) for x in rec["search_log"])
            stats["raw_results"] += sum(x["n_results"] for x in rec["search_log"])
            for x in rec["search_log"]:
                us = x.get("usage") or {}
                stats["input_tokens"] += us.get("input") or 0; stats["output_tokens"] += us.get("output") or 0
                stats["grounding_queries"] += us.get("searches") or 0
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{i}/{len(todo)}] {el/60:.1f}min | avg_ev={stats['evidence']/max(stats['samples'],1):.2f} "
                      f"zero_ev={stats['zero_evidence']} rewritten={stats['rewritten']}/{stats['queries']} "
                      f"search_err={stats['search_errors']} grounding_q={stats['grounding_queries']}", flush=True)
    log = dict(backend=a.backend, model=a.model, query_path=a.query_path, out_path=str(out), blocked_domains=blocked,
               max_queries_per_sample=a.max_queries_per_sample, max_results_per_query=a.max_results_per_query,
               **stats, minutes=round((time.time() - t0) / 60, 2),
               avg_input_tokens_per_query=round(stats["input_tokens"] / max(stats["queries"], 1), 1),
               avg_grounding_queries_per_query=round(stats["grounding_queries"] / max(stats["queries"], 1), 2),
               avg_raw_results_per_query=round(stats["raw_results"] / max(stats["queries"], 1), 2))
    Path(a.log_path or str(out).replace(".jsonl", "_log.json")).write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
