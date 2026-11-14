import re
from urllib.parse import urlparse






BAD_DOMAINS = [
    "wordow.com",
    "wordreference.com",
    "redkiwiapp.com",
    "namu.wiki",
    "engram.us",
    "wiktionary.org",
    "dictionary.com",
    "cambridge.org",
    "merriam-webster.com",
    "collinsdictionary.com",
    "reverso.net",
    "bab.la",
    "vocabulary.com",
    "translate.google",
    "google.co.jp",
    "support.microsoft.com",
    "microsoft.com",
    "play.google.com",
    "wooribank.com",
    "wooricard.com",
    "sogou.com",
    "zhihu.com",
    "windowsforum.com",
    "howtogeek.com",
    "intel.com",
    "blackbox.ai",
]



# Non-English filter terms are intentionally kept for the retrieval audit.
BAD_TEXT_TERMS = [
    "dictionary",
    "meaning",
    "translation",
    "translator",
    "뜻",
    "의미",
    "영어 사전",
    "번역",
    "download",
    "driver",
    "dark mode",
    "windows",
    "microsoft support",
    "google 翻訳",
]


def get_domain(url):
    try:
        netloc = urlparse(url or "").netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def has_cjk(text):
    text = text or ""
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            return True
        if "\u3040" <= ch <= "\u30ff":
            return True
        if "\uac00" <= ch <= "\ud7a3":
            return True
    return False


def tokenize_for_overlap(text):
    text = text or ""
    text = text.lower()
    text = re.sub(r'["“”]', " ", text)
    toks = re.findall(r"[a-z0-9][a-z0-9\-]+", text)

    stop = {
        "image", "photo", "picture", "fact", "check",
        "the", "and", "with", "during", "near", "from",
        "this", "that", "into", "onto", "a", "an",
        "in", "on", "at", "of", "to", "for", "by",
        "is", "are", "was", "were"
    }

    return [t for t in toks if t not in stop and len(t) > 2]


def evidence_relevance_score(query, title, snippet):
    q_terms = tokenize_for_overlap(query)
    text_terms = set(tokenize_for_overlap((title or "") + " " + (snippet or "")))

    if not q_terms:
        return 0.0, 0, []

    matched = [t for t in q_terms if t in text_terms]
    score = len(matched) / max(len(set(q_terms)), 1)

    return score, len(matched), matched


def reject_reason(item, query, min_overlap=2):
    title = item.get("title") or ""
    snippet = item.get("snippet") or ""
    url = item.get("url") or ""
    domain = get_domain(url)
    joined = f"{title} {snippet}".lower()

    if any(bad in domain for bad in BAD_DOMAINS):
        return "bad_domain"

    if any(term.lower() in joined for term in BAD_TEXT_TERMS):
        return "bad_title_or_snippet"

    if has_cjk(title + " " + snippet):
        return "non_english_result"

    _, n_match, _ = evidence_relevance_score(query, title, snippet)

    if n_match < min_overlap:
        return f"low_keyword_overlap:{n_match}"

    return None


def dedup_evidence(evidence):
    seen = set()
    out = []

    for e in evidence:
        url = e.get("url") or ""
        title = e.get("title") or ""
        key = url.strip().lower() or title.strip().lower()

        if not key:
            continue

        if key in seen:
            continue

        seen.add(key)
        out.append(e)

    return out

