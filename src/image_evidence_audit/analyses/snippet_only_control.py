"""Test evidence without URL and query metadata."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import is_fc

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
LABELS = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(LABELS)}
O = "outputs/VERITE/full_usable/main_comparison"; S = "data/VERITE/processed/full_usable/splits_gemini"
MODELS = {"Qwen3-VL-8B": "qwen3vl_8b", "InternVL3.5-8B": "internvl35_8b"}
B = 10000


def sid(r): return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return {sid(r): r for r in map(json.loads, (l for l in open(p, encoding="utf-8") if l.strip()))} if p.exists() else None


def group_of(image_path, fallback):
    m = re.search(r"_(\d+)$", Path(str(image_path or "")).stem)
    return m.group(1) if m else fallback


def stats(g, p):
    return np.concatenate([np.stack([(g == c) & (p == c), g == c, p == c], 1) for c in range(3)], 1).astype(float)


def f1_from(Sx):
    f = 0
    for c in range(3):
        tp, gc, pc = Sx[..., 3 * c], Sx[..., 3 * c + 1], Sx[..., 3 * c + 2]
        d = gc + pc
        f = f + np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0)
    return f / 3


def boot(g, a, b, groups):
    ug, gi = np.unique(groups, return_inverse=True); G = len(ug)
    Sa = np.zeros((G, 9)); Sb = np.zeros((G, 9)); np.add.at(Sa, gi, stats(g, a)); np.add.at(Sb, gi, stats(g, b))
    W = np.random.RandomState(1).multinomial(G, np.full(G, 1 / G), size=B).astype(float)
    d = f1_from(W @ Sa) - f1_from(W @ Sb); e = float(f1_from(Sa.sum(0)) - f1_from(Sb.sum(0)))
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return f"{e:+.4f}{'*' if p < .05 else ' '} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}] p={p:.4f}"


feat = load(f"{S}/verite_stage1_features_test.jsonl"); cache = load(f"{S}/retrieved_evidence_brave_q4_k10_test.jsonl")
fc5 = {k: any(is_fc(x.get("url")) for x in (e.get("evidence") or [])[:5]) for k, e in cache.items()}
rows = []
for M, T in MODELS.items():
    for kind, suf in [("uncalibrated", "_reparsed.jsonl"), ("calibrated (calp)", "_calp_reparsed.jsonl")]:
        Sp = load(f"{O}/vlm_only/{T}_vlm_only_confidence_test_v2{suf}")
        R = {v: load(f"{O}/vlm_rag/{T}_rag_confidence_test_gemini{v}_v2{suf}") for v in ["", "_hideuq", "_nofc"]}
        if Sp is None or any(x is None for x in R.values()):
            print(f"[skip] {M} {kind}: missing files", {v or 'real': x is not None for v, x in R.items()}); continue
        ids = sorted(k for k in Sp if all(k in x for x in R.values()) and Sp[k].get("gold_label") in LID)
        g = np.array([LID[Sp[k]["gold_label"]] for k in ids]); grp = np.array([group_of(feat.get(k, {}).get("image_path"), k) for k in ids])
        s = np.array([LID.get(Sp[k].get("pred_label"), 3) for k in ids])
        P = {v: np.array([LID.get(R[v][k].get("pred_label"), 3) for k in ids]) for v in R}
        P = {v: np.where(p == 3, s, p) for v, p in P.items()}
        fcm = np.array([fc5.get(k, False) for k in ids])
        for sub, m in [("all", np.ones(len(ids), bool)), ("with fact-checking", fcm), ("without fact-checking", ~fcm)]:
            rows.append({"verifier": M, "calibration": kind, "sample group": f"{sub} ({m.sum()})",
                         "real−SLM": boot(g[m], P[""][m], s[m], grp[m]), "hideuq−SLM": boot(g[m], P["_hideuq"][m], s[m], grp[m]),
                         "nofc−SLM": boot(g[m], P["_nofc"][m], s[m], grp[m]),
                         "real−hideuq (URL/query effect)": boot(g[m], P[""][m], P["_hideuq"][m], grp[m]),
                         "hideuq−nofc (fact-check article effect)": boot(g[m], P["_hideuq"][m], P["_nofc"][m], grp[m])})
D = pd.DataFrame(rows); Path("outputs/revision").mkdir(parents=True, exist_ok=True); D.to_csv("outputs/revision/snippet_only.csv", index=False)
print(f"===== Snippet-only condition: VERITE test, Always-RAG, image-group bootstrap {B} resamples (* = 95% CI excludes zero)")
for (M, kind), d in D.groupby(["verifier", "calibration"], sort=False):
    print(f"\n--- {M} | {kind}"); print(d.drop(columns=["verifier", "calibration"]).to_string(index=False))
