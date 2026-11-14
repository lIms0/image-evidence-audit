"""Evaluate image swaps under unified prompts and pairwise metrics."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.image_swap_pairs import pairs

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 40)
LABELS = ["true", "miscaptioned", "out-of-context"]; OOC = "out-of-context"; B = 10000
O = "outputs/VERITE/full_usable/main_comparison"; OU = f"{O}/unified"; OUT = Path("outputs/revision"); OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"Llama-3.2-3B": ("llama32_3b", "txt"), "Llama-3.1-8B": ("llama31_8b", "txt"), "Qwen2.5-VL-3B": ("qwen25vl_3b", "vlm"),
        "Qwen2.5-VL-7B": ("qwen25vl_7b", "vlm"), "Qwen3-VL-8B": ("qwen3vl_8b", "vlm"), "InternVL3.5-8B": ("internvl35_8b", "vlm")}


def cfg(prompt, t, kind):
    if prompt == "unified":
        s = f"{OU}/{t}_slm_only_confidence_{{sp}}_uni" if kind == "txt" else f"{OU}/{t}_vlm_only_confidence_{{sp}}_uni"
        r = f"{OU}/{t}_always_rag_confidence_{{sp}}_gemini_uni" if kind == "txt" else f"{OU}/{t}_rag_confidence_{{sp}}_gemini_uni"
        return dict(slm=s, rag=r, swap=f"{OU}/{t}_rag_swap_test_uni")
    s = f"{O}/slm_only/{t}_slm_only_confidence_{{sp}}_v2" if kind == "txt" else f"{O}/vlm_only/{t}_vlm_only_confidence_{{sp}}_v2"
    r = f"{O}/always_rag/{t}_always_rag_confidence_{{sp}}_gemini_v2" if kind == "txt" else f"{O}/vlm_rag/{t}_rag_confidence_{{sp}}_gemini_v2"
    return dict(slm=s, rag=r, swap=f"{O}/swap/{t}_rag_swap_test")


def sid(r): return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return {sid(r): r for r in map(json.loads, (l for l in open(p, encoding="utf-8") if l.strip()))} if p.exists() else None


def P3(r): return np.array([r["p_true"], r["p_mis"], r["p_ooc"]], float)


def preds(base, suf, prior_base=None):
    d = load(f"{base}{suf}.jsonl")
    if d is not None or suf == "_reparsed" or prior_base is None:
        return {k: r.get("pred_label") for k, r in d.items()} if d else None
    sc, dv = load(f"{base}_scored.jsonl"), load(f"{prior_base}_scored.jsonl")
    if not (sc and dv):
        return None
    prior = np.mean([P3(r) for r in dv.values() if "p_true" in r], 0)
    return {k: LABELS[int(np.argmax(P3(r) / prior))] for k, r in sc.items() if "p_true" in r}


pr_, _ = pairs(); n = len(pr_); T = [t for t, _ in pr_]; Oo = [o for _, o in pr_]
W = np.random.RandomState(1).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
pci = lambda x: f"{x.mean():.3f}"


def pdiff(x, y):
    d = W @ (x - y) / W.sum(1); p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return (x - y).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), p


fmt = lambda t: f"{t[0]:+.3f}{'*' if t[3] < .05 else ''} [{t[1]:+.3f},{t[2]:+.3f}]"


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj


rows1, rows2, missing = [], [], []
for prompt in ["unified", "original"]:
    for kind_c, suf in [("uncalibrated", "_reparsed"), ("calibrated", "_calp_reparsed")]:
        for M, (t, kd) in TAGS.items():
            c = cfg(prompt, t, kd)
            s = preds(c["slm"].format(sp="test"), suf); r = preds(c["rag"].format(sp="test"), suf)
            sw = preds(c["swap"], suf, prior_base=c["rag"].format(sp="dev"))
            if not (s and r and sw) or not all(k in s and k in r for k in T + Oo) or not all(k in sw for k in Oo):
                missing.append(f"{prompt} {kind_c} {M} (No-RAG {bool(s)}, RAG {bool(r)}, Swap {bool(sw)})"); continue
            a = lambda d, ids: np.array([str(d.get(k)) for k in ids])
            nt, no, rt, ro, so = a(s, T), a(s, Oo), a(r, T), a(r, Oo), a(sw, Oo)
            OR = lambda y: (y == OOC).astype(float); TR = lambda x: (x == "true").astype(float)
            PA = lambda x, y: ((x == "true") & (y == OOC)).astype(float); F = lambda x, y: (x != y).astype(float)
            if prompt == "unified":
                dooc = pdiff(OR(so), OR(no))
                rows1.append({"calibration": kind_c, "verifier": M, "OOC rate No-RAG": pci(OR(no)), "OOC rate Swap": pci(OR(so)),
                              "OOC rate delta Swap−NoRAG": fmt(dooc), "_p": dooc[3], "_hi": dooc[2],
                              "flip rate No-RAG": pci(F(nt, no)), "flip rate Swap": pci(F(rt, so)), "flip rate delta Swap−NoRAG": fmt(pdiff(F(rt, so), F(nt, no))),
                              "pair accuracy No-RAG": pci(PA(nt, no)), "pair accuracy Swap": pci(PA(rt, so)), "pair accuracy delta Swap−NoRAG": fmt(pdiff(PA(rt, so), PA(nt, no)))})
            rows2.append({"prompt": prompt, "calibration": kind_c, "verifier": M,
                          "T→true No-RAG": pci(TR(nt)), "T→true RAG": pci(TR(rt)), "RAG−NoRAG T→true": fmt(pdiff(TR(rt), TR(nt))),
                          "O→OOC No-RAG": pci(OR(no)), "O→OOC RAG own evidence": pci(OR(ro)), "O→OOC Swap": pci(OR(so)),
                          "pair accuracy No-RAG": pci(PA(nt, no)), "pair accuracy RAG own evidence": pci(PA(rt, ro)), "pair accuracy Swap": pci(PA(rt, so)),
                          "pair accuracy RAG−NoRAG": fmt(pdiff(PA(rt, ro), PA(nt, no))), "pair accuracy Swap−NoRAG": fmt(pdiff(PA(rt, so), PA(nt, no)))})
for m in missing:
    print("[skip]", m)
D1 = pd.DataFrame(rows1)
print(f"===== (1) Unified-prompt image swaps, caption-sharing {n} pairs, paired bootstrap {B} resamples (* = 95% CI excludes zero)")
if len(D1):
    for kc, d in D1.groupby("calibration", sort=False):
        d = d.copy(); d["Holm p (OOC rate)"] = [f"{x:.4f}" for x in holm(d["_p"].values)]
        print(f"\n--- {kc}"); print(d.drop(columns=["calibration", "_p", "_hi"]).set_index("verifier").T.to_string())
        if kc == "uncalibrated":
            sup = {m: h < 0 for m, h in zip(d["verifier"], d["_hi"])}; k = sum(sup.values())
            print(f"\n[A-3b recorded criterion] OOC rate Swap−NoRAG CI upper bound < 0: " + ", ".join(f"{m} {'supported' if v else 'not supported'}" for m, v in sup.items())
                  + f" → {k}/{len(sup)}, {'extended H3 supported' if k >= 4 and len(sup) == 6 else ('extended H3 not supported' if len(sup) == 6 else 'all six verifiers required to apply criterion')}")
    D1.drop(columns=["_p", "_hi"]).to_csv(OUT / "a3b_swap_unified.csv", index=False)
D2 = pd.DataFrame(rows2); D2.to_csv(OUT / "a3b_pairs.csv", index=False)
print(f"\n===== (2) Pairwise analysis, {n} pairs. T→true is the True-image classification rate; pair accuracy requires both labels correct")
for (pr, kc), d in D2.groupby(["prompt", "calibration"], sort=False):
    print(f"\n--- {pr} prompt | {kc}"); print(d.drop(columns=["prompt", "calibration"]).set_index("verifier").T.to_string())
