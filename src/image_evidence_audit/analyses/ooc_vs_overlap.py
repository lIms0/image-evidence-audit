"""Analyze caption-evidence overlap and OOC predictions."""
import json, re, argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STOP = set(("the a an and or of to in on at for with by from as is are was were be been being this that these those "
            "it its into over after before about than then there their his her they them he she we you not no but "
            "if so out up has have had who what when where which while will would can could said says new").split())
MODELS = {
    "Llama-3B": ("{O}/slm_only/llama32_3b_slm_only_confidence_test_v2_reparsed.jsonl",
                 "{O}/always_rag/llama32_3b_always_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
    "Llama-8B": ("{O}/slm_only/llama31_8b_slm_only_confidence_test_v2_reparsed.jsonl",
                 "{O}/always_rag/llama31_8b_always_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
    "Qwen-VL-3B": ("{O}/vlm_only/qwen25vl_3b_vlm_only_confidence_test_v2_reparsed.jsonl",
                   "{O}/vlm_rag/qwen25vl_3b_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
    "Qwen-VL-7B": ("{O}/vlm_only/qwen25vl_7b_vlm_only_confidence_test_v2_reparsed.jsonl",
                   "{O}/vlm_rag/qwen25vl_7b_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
    "Qwen3-VL-8B": ("{O}/vlm_only/qwen3vl_8b_vlm_only_confidence_test_v2_reparsed.jsonl",
                    "{O}/vlm_rag/qwen3vl_8b_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
    "InternVL3.5-8B": ("{O}/vlm_only/internvl35_8b_vlm_only_confidence_test_v2_reparsed.jsonl",
                       "{O}/vlm_rag/internvl35_8b_rag_confidence_test_gemini{var}_v2_reparsed.jsonl"),
}
OOC = "out-of-context"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sid(r):
    return str(r.get("sample_id", r.get("id")))


def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s or "").lower()) if len(w) >= 3 and w not in STOP}


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); m = ~np.isnan(s)
    y, s = y[m], s[m]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/mechanism")
    ap.add_argument("--max_ev", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for DS in ["VERITE", "MMFB"]:
        S = f"data/{DS}/processed/full_usable/splits_gemini"; O = f"outputs/{DS}/full_usable/main_comparison"
        feat = {sid(r): r for r in load(f"{S}/verite_stage1_features_test.jsonl")}
        ov = {}
        for var in ["", "_shuf"]:
            ov[var] = {}
            for e in load(f"{S}/retrieved_evidence_brave_q4_k10_test{var}.jsonl"):
                k = sid(e); ct = toks(feat.get(k, {}).get("claim"))
                et = set().union(*[toks(x.get("title")) | toks(x.get("snippet")) for x in (e.get("evidence") or [])[: a.max_ev]] or [set()])
                ov[var][k] = len(ct & et) / len(ct) if ct else np.nan
        for M, (slm_t, rag_t) in MODELS.items():
            slm_p = Path(slm_t.format(O=O))
            if not slm_p.exists():
                print("skip", M, DS); continue
            slm = {sid(r): r.get("pred_label") for r in load(slm_p)}
            R = {var: {sid(r): r.get("pred_label") for r in load(rag_t.format(O=O, var=var))} for var in ["", "_shuf", "_empty"]}
            ids = [k for k in feat if k in R[""] and feat[k].get("label") in ("true", "miscaptioned", OOC)]
            gold = np.array([feat[k]["label"] == OOC for k in ids])
            clip = np.array([float(feat[k].get("clip_similarity_raw")) if feat[k].get("clip_similarity_raw") is not None else np.nan for k in ids])
            o_real = np.array([ov[""].get(k, np.nan) for k in ids])
            pr = np.array([R[""].get(k) == OOC for k in ids])
            ps = np.array([R["_shuf"].get(k) == OOC for k in ids])
            pe = np.array([R["_empty"].get(k) == OOC for k in ids])
            sl = np.array([slm.get(k) == OOC for k in ids])
            rows.append(dict(model=M, dataset=DS, n=len(ids),
                             overlap_real=np.nanmean(o_real), overlap_shuf=np.nanmean([ov["_shuf"].get(k, np.nan) for k in ids]),
                             ooc_rate_slm=sl.mean(), ooc_rate_real=pr.mean(), ooc_rate_shuf=ps.mean(), ooc_rate_empty=pe.mean(),
                             AUROC_overlap_rag=auroc(pr, -o_real), AUROC_gold_rag=auroc(pr, gold), AUROC_clip_rag=auroc(pr, -clip),
                             AUROC_gold_slm=auroc(sl, gold), AUROC_clip_slm=auroc(sl, -clip)))
            q = pd.qcut(pd.Series(o_real), 5, labels=False, duplicates="drop")
            df = pd.DataFrame(dict(q=q, o=o_real, g=gold, p=pr)).dropna()
            curves[(M, DS)] = dict(
                gold=df[df.g].groupby("q").agg(x=("o", "mean"), y=("p", "mean")),
                other=df[~df.g].groupby("q").agg(x=("o", "mean"), y=("p", "mean")),
                shuf=(np.nanmean([ov["_shuf"].get(k, np.nan) for k in ids]), ps.mean()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "ooc_vs_overlap.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))

    ms = list(MODELS); fig, axes = plt.subplots(2, len(ms), figsize=(3.2 * len(ms), 5.6), sharey=True)
    for i, DS in enumerate(["VERITE", "MMFB"]):
        for j, M in enumerate(ms):
            ax = axes[i, j]
            if (M, DS) not in curves:
                ax.axis("off"); continue
            c = curves[(M, DS)]
            ax.plot(c["gold"].x, c["gold"].y, "o-", label="real evidence, gold OOC")
            ax.plot(c["other"].x, c["other"].y, "s--", label="real evidence, gold not OOC")
            ax.plot([c["shuf"][0]], [c["shuf"][1]], "k^", ms=9, label="shuffled evidence (all)")
            ax.set_title(f"{M} / {DS}", fontsize=9); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=.3)
            if i == 1: ax.set_xlabel("claim–evidence overlap")
            if j == 0: ax.set_ylabel("P(RAG predicts OOC)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig_ooc_vs_overlap.png", dpi=200)
    print("saved:", out / "ooc_vs_overlap.csv", out / "fig_ooc_vs_overlap.png")


if __name__ == "__main__":
    main()
