"""Compare calibrated No-RAG and retrieval predictions."""
import json
from pathlib import Path
import numpy as np, pandas as pd

LABELS = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(LABELS)}
MODELS = {
    "Llama-3B": ("slm_only/llama32_3b_slm_only_confidence_test_v2", "always_rag/llama32_3b_always_rag_confidence_test_gemini{v}_v2"),
    "Llama-8B": ("slm_only/llama31_8b_slm_only_confidence_test_v2", "always_rag/llama31_8b_always_rag_confidence_test_gemini{v}_v2"),
    "Qwen2.5-VL-3B": ("vlm_only/qwen25vl_3b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_3b_rag_confidence_test_gemini{v}_v2"),
    "Qwen2.5-VL-7B": ("vlm_only/qwen25vl_7b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_7b_rag_confidence_test_gemini{v}_v2"),
    "Qwen3-VL-8B": ("vlm_only/qwen3vl_8b_vlm_only_confidence_test_v2", "vlm_rag/qwen3vl_8b_rag_confidence_test_gemini{v}_v2"),
    "InternVL3.5-8B": ("vlm_only/internvl35_8b_vlm_only_confidence_test_v2", "vlm_rag/internvl35_8b_rag_confidence_test_gemini{v}_v2"),
}


def load(p):
    p = Path(p)
    return {str(r.get("sample_id", r.get("id"))): r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else None


def mf1(g, p):
    f = 0.0
    for c in range(3):
        tp = np.sum((g == c) & (p == c)); d = np.sum(g == c) + np.sum(p == c)
        f += 0 if d == 0 else 2 * tp / d
    return f / 3


def boot(g, a, b, n=2000):
    rs = np.random.RandomState(1); N = len(g); d = []
    for _ in range(n):
        i = rs.randint(0, N, N); d.append(mf1(g[i], a[i]) - mf1(g[i], b[i]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


rows = []
for DS in ["VERITE", "MMFB"]:
    O = f"outputs/{DS}/full_usable/main_comparison"
    for M, (sb, rb) in MODELS.items():
        for v in ["", "_nofc"]:
            for kind, suf in [("raw", "_reparsed.jsonl"), ("cal", "_calp_reparsed.jsonl")]:
                S = load(f"{O}/{sb}{suf}"); R = load(f"{O}/{rb.format(v=v)}{suf}")
                if S is None or R is None:
                    continue
                ids = [k for k in S if k in R and S[k].get("gold_label") in LID]
                g = np.array([LID[S[k]["gold_label"]] for k in ids])
                s = np.array([LID.get(S[k].get("pred_label"), 3) for k in ids])
                r = np.array([LID.get(R[k].get("pred_label"), 3) for k in ids])
                m, lo, hi = boot(g, r, s)
                rows.append(dict(dataset=DS, model=M, evidence=v[1:] or "real", calib=kind, n=len(ids),
                                 slm=mf1(g, s), always_rag=mf1(g, r), diff=m, ci_lo=lo, ci_hi=hi, sig="*" if lo > 0 or hi < 0 else ""))
T = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
Path("outputs/calibration").mkdir(parents=True, exist_ok=True)
T.to_csv("outputs/calibration/rag_vs_slm_fair.csv", index=False)
