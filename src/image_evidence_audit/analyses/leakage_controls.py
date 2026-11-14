"""Compare fact-checking and count-matched evidence controls."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import is_fc

pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
LABELS = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(LABELS)}
O = "outputs/VERITE/full_usable/main_comparison"; S = "data/VERITE/processed/full_usable/splits_gemini"; B = 10000
MODELS = {
    "Llama-3.2-3B": ("slm_only/llama32_3b_slm_only_confidence_test_v2", "always_rag/llama32_3b_always_rag_confidence_{sp}_gemini{v}_v2"),
    "Llama-3.1-8B": ("slm_only/llama31_8b_slm_only_confidence_test_v2", "always_rag/llama31_8b_always_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen2.5-VL-3B": ("vlm_only/qwen25vl_3b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_3b_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen2.5-VL-7B": ("vlm_only/qwen25vl_7b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_7b_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen3-VL-8B": ("vlm_only/qwen3vl_8b_vlm_only_confidence_test_v2", "vlm_rag/qwen3vl_8b_rag_confidence_{sp}_gemini{v}_v2"),
    "InternVL3.5-8B": ("vlm_only/internvl35_8b_vlm_only_confidence_test_v2", "vlm_rag/internvl35_8b_rag_confidence_{sp}_gemini{v}_v2"),
}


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
    return f"{e:+.3f}{'*' if p < .05 else ''} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]"


P3 = lambda r: np.array([r["p_true"], r["p_mis"], r["p_ooc"]], float)
feat = load(f"{S}/verite_stage1_features_test.jsonl"); cache = load(f"{S}/retrieved_evidence_brave_q4_k10_test.jsonl")
cm_cache = load(f"{S}/retrieved_evidence_brave_q4_k10_test_cntmatch.jsonl") or {}
fc5 = {k: any(is_fc(x.get("url")) for x in (e.get("evidence") or [])[:5]) for k, e in cache.items()}
rows = []
for M, (sb, rb) in MODELS.items():
    R = lambda v, suf: load(f"{O}/{rb.format(sp='test', v=v)}{suf}")
    for kind, suf in [("uncalibrated", "_reparsed.jsonl"), ("calibrated (calp)", "_calp_reparsed.jsonl")]:
        Sp = load(f"{O}/{sb}{suf}")
        C = {"real": R("", suf), "hideuq": R("_hideuq", suf), "nofc": R("_nofc", suf)}
        if Sp is None or C["real"] is None:
            print(f"[skip] {M} {kind}: No-RAG or real-evidence file missing"); continue
        cm = R("_cntmatch", "_reparsed.jsonl") if kind == "uncalibrated" else None
        if kind != "uncalibrated":
            sc, dv = R("_cntmatch", "_scored.jsonl"), load(f"{O}/{rb.format(sp='dev', v='')}_scored.jsonl")
            if sc and dv:
                prior = np.mean([P3(r) for r in dv.values() if "p_true" in r], 0)
                cm = {k: dict(pred_label=LABELS[int(np.argmax(P3(r) / prior))]) for k, r in sc.items() if "p_true" in r}
        if cm:
            C["cntmatch"] = {k: (cm.get(k) or C["real"][k]) for k in C["real"]}
        C = {c: v for c, v in C.items() if v is not None}
        ids = sorted(k for k in Sp if all(k in v for v in C.values()) and Sp[k].get("gold_label") in LID)
        g = np.array([LID[Sp[k]["gold_label"]] for k in ids]); grp = np.array([group_of(feat.get(k, {}).get("image_path"), k) for k in ids])
        s = np.array([LID.get(Sp[k].get("pred_label"), 3) for k in ids])
        P = {c: np.where((x := np.array([LID.get(v[k].get("pred_label"), 3) for k in ids])) == 3, s, x) for c, v in C.items()}
        subsets = [("all", np.ones(len(ids), bool)), ("with fact-checking", np.array([fc5.get(k, False) for k in ids]))]
        if "cntmatch" in C:
            subsets += [("count changed", np.array([k in cm_cache for k in ids])),
                        ("exact count matched", np.array([bool(cm_cache.get(k, {}).get("cntmatch_feasible")) for k in ids]))]
        for sub, m in subsets:
            row = {"verifier": M, "calibration": kind, "sample group": f"{sub} ({int(m.sum())})"}
            for c in P:
                row[f"{c}−SLM"] = boot(g[m], P[c][m], s[m], grp[m])
            for a, b, nm in [("real", "hideuq", "real−hideuq (URL/query metadata)"), ("hideuq", "nofc", "hideuq−nofc (fact-check articles)"),
                             ("real", "cntmatch", "real−cntmatch (count reduction)"), ("cntmatch", "nofc", "cntmatch−nofc (count-matched fact-checking)")]:
                if a in P and b in P:
                    row[nm] = boot(g[m], P[a][m], P[b][m], grp[m])
            rows.append(row)
D = pd.DataFrame(rows); Path("outputs/revision").mkdir(parents=True, exist_ok=True); D.to_csv("outputs/revision/leak_controls.csv", index=False)
print(f"===== Leakage-control decomposition: VERITE test, Always-RAG − No-RAG and pairwise control differences, image-group bootstrap {B} resamples (* = 95% CI excludes zero)")
for (M, kind), d in D.groupby(["verifier", "calibration"], sort=False):
    print(f"\n--- {M} | {kind}"); print(d.drop(columns=["verifier", "calibration"]).dropna(axis=1, how="all").set_index("sample group").T.to_string())
