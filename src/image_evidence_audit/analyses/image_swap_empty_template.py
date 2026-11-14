"""Evaluate the image-swap empty-evidence control."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.image_swap_pairs import pairs, load, sid, O, MODELS, OUT, cal_swap

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
LABELS = ["true", "miscaptioned", "out-of-context"]; OOC = "out-of-context"; B = 10000
pr, _ = pairs(); n = len(pr); T = [t for t, _ in pr]; Oo = [o for _, o in pr]
W = np.random.RandomState(1).multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def preds(path):
    d = load(path)
    return {sid(r): str(r.get("pred_label")) for r in d} if d else None


def ci(x):
    d = W @ x / W.sum(1)
    return float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def diff(x, y):
    d = W @ (x - y) / W.sum(1)
    return float((x - y).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"
f4 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"
for kind, suf in [("uncalibrated (greedy)", "_reparsed.jsonl"), ("calibrated (calp)", "_calp_reparsed.jsonl")]:
    rows, trans, tests = [], [], []
    for M, (sb, rb, tag) in MODELS.items():
        S = preds(f"{O}/{sb.format(sp='test')}{suf}"); R = preds(f"{O}/{rb.format(sp='test')}{suf}")
        E = preds(f"{O}/{rb.replace('_gemini_v2', '_gemini_empty_v2').format(sp='test')}{suf}")
        if kind.startswith("uncalibrated"):
            SW = preds(f"{O}/swap/{tag}_rag_swap_test_reparsed.jsonl")
        else:
            SW = cal_swap(tag, rb)
        if not (S and R and E and SW):
            print(f"[skip] {kind} {M}: missing files (NoRAG {bool(S)}, real {bool(R)}, empty {bool(E)}, swap {bool(SW)})"); continue
        g = lambda d, ids: np.array([d.get(k, "nan") for k in ids])
        arms = {"NoRAG": (g(S, T), g(S, Oo)), "Empty": (g(E, T), g(E, Oo)), "Swap": (g(R, T), g(SW, Oo))}
        st = {a: dict(flip=(pt != po).astype(float), both=((pt == "true") & (po == OOC)).astype(float), ooc=(po == OOC).astype(float))
              for a, (pt, po) in arms.items()}
        row = dict(verifier=M, n_pairs=n)
        for a in arms:
            row[f"{a}_flip"] = f3(ci(st[a]["flip"])); row[f"{a}_both"] = f3(ci(st[a]["both"])); row[f"{a}_ooc_rec"] = f3(ci(st[a]["ooc"]))
        d_se = diff(st["Swap"]["flip"], st["Empty"]["flip"]); d_en = diff(st["Empty"]["flip"], st["NoRAG"]["flip"])
        d_sn = diff(st["Swap"]["flip"], st["NoRAG"]["flip"]); b_sn = diff(st["Swap"]["both"], st["NoRAG"]["both"])
        b_en = diff(st["Empty"]["both"], st["NoRAG"]["both"]); o_se = diff(st["Swap"]["ooc"], st["Empty"]["ooc"])
        tests.append((M, d_se, d_sn))
        row.update({"flip Swap−Empty (A-2)": f4(d_se) + f" p={d_se[3]:.4f}", "flip Empty−NoRAG": f4(d_en) + f" p={d_en[3]:.4f}",
                    "flip Swap−NoRAG (2b)": f4(d_sn) + f" p={d_sn[3]:.4f}", "both Swap−NoRAG": f4(b_sn) + f" p={b_sn[3]:.4f}",
                    "both Empty−NoRAG": f4(b_en) + f" p={b_en[3]:.4f}", "ooc_rec Swap−Empty": f4(o_se) + f" p={o_se[3]:.4f}"})
        rows.append(row)
        for a, (pt, po) in arms.items():
            tab = pd.crosstab(pd.Categorical(pt, LABELS + ["nan"]), pd.Categorical(po, LABELS + ["nan"]), dropna=False)
            for i in tab.index:
                for j in tab.columns:
                    if tab.loc[i, j]:
                        trans.append(dict(verifier=M, arm=a, pred_on_true_image=i, pred_on_ooc_image=j, count=int(tab.loc[i, j])))
    if not rows:
        continue
    df = pd.DataFrame(rows).set_index("verifier")
    if tests:
        hse = holm([t[1][3] for t in tests]); hsn = holm([t[2][3] for t in tests])
        for (M, a, b), h1, h2 in zip(tests, hse, hsn):
            df.loc[M, "Holm p: Swap−Empty"] = f"{h1:.4f}"; df.loc[M, "Holm p: Swap−NoRAG"] = f"{h2:.4f}"
            df.loc[M, "H2 supported (CI upper < 0)"] = "yes" if a[2] < 0 else "no"
    tag = "raw" if kind.startswith("uncalibrated") else "cal"
    df.to_csv(OUT / f"E2b_pairs_{tag}.csv"); pd.DataFrame(trans).to_csv(OUT / f"E2b_transitions_{tag}.csv", index=False)
    print(f"\n===== caption-sharing pairs:  {n} pairs, {kind}, paired bootstrap {B} resamples")
    print("  flip = fraction of predictions changed by image / both = True image labeled True and OOC image labeled OOC / ooc_rec = OOC image labeled OOC")
    print("  NoRAG = No-RAG prompt / Empty = RAG prompt with empty evidence / Swap = RAG prompt with evidence from True partner")
    print(df.T.to_string())
    if "H2 supported (CI upper < 0)" in df:
        k = int((df["H2 supported (CI upper < 0)"] == "yes").sum()); print(f"\n  → A-2 H2 supporting verifiers: {k}/{len(df)} ({'overall hypothesis supported' if k >= 4 else 'overall hypothesis not supported'})")
    print(f"  transition matrix: {OUT / f'E2b_transitions_{tag}.csv'}")
