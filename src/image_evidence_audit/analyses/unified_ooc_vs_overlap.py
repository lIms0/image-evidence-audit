"""Analyze OOC decisions and caption-evidence overlap under unified prompts."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

from image_evidence_audit.analyses.ooc_vs_overlap import toks

OUT = Path("outputs/revision"); OUT.mkdir(parents=True, exist_ok=True)
try:
    import statsmodels.api as sm
except Exception:
    sm = None
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
L = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(L)}; OOC = "out-of-context"
TAGS = {"Llama-3.2-3B": ("llama32_3b", "txt"), "Llama-3.1-8B": ("llama31_8b", "txt"), "Qwen2.5-VL-3B": ("qwen25vl_3b", "vlm"),
        "Qwen2.5-VL-7B": ("qwen25vl_7b", "vlm"), "Qwen3-VL-8B": ("qwen3vl_8b", "vlm"), "InternVL3.5-8B": ("internvl35_8b", "vlm")}
Odir = lambda DS: f"outputs/{DS}/full_usable/main_comparison"
Sdir = lambda DS: f"data/{DS}/processed/full_usable/splits_gemini"


def bases(DS, t, kd, prompt):
    O = Odir(DS)
    if prompt == "unified":
        OU = f"{O}/unified"
        ns = f"{OU}/{t}_slm_only_confidence_test_uni" if kd == "txt" else f"{OU}/{t}_vlm_only_confidence_test_uni"
        nr = f"{OU}/{t}_always_rag_confidence_test_gemini_uni" if kd == "txt" else f"{OU}/{t}_rag_confidence_test_gemini_uni"
    else:
        ns = f"{O}/slm_only/{t}_slm_only_confidence_test_v2" if kd == "txt" else f"{O}/vlm_only/{t}_vlm_only_confidence_test_v2"
        nr = f"{O}/always_rag/{t}_always_rag_confidence_test_gemini_v2" if kd == "txt" else f"{O}/vlm_rag/{t}_rag_confidence_test_gemini_v2"
    return ns, nr


def sid(r): return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return {sid(r): r for r in map(json.loads, (l for l in open(p, encoding="utf-8") if l.strip()))} if p.exists() else None


def auc(y, s):
    m = ~np.isnan(s); y, s = y[m], s[m]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def logit(y, X):
    X = X.copy()
    for j in (0, 2):
        X[:, j] = (X[:, j] - X[:, j].mean()) / (X[:, j].std() or 1.0)
    out = {}
    if sm is not None:
        try:
            fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200); ci = fit.conf_int()
            for i, nm in enumerate(["overlap_z", "gold_ooc", "clip_z"], start=1):
                out[nm] = (float(fit.params[i]), float(ci[i][0]), float(ci[i][1]), float(fit.pvalues[i]))
            return out
        except Exception as ex:
            print("  [statsmodels error]", ex)
    from sklearn.linear_model import LogisticRegression
    rs = np.random.RandomState(0); cs = []
    base = LogisticRegression(C=1e6, max_iter=1000).fit(X, y).coef_[0]
    for _ in range(1000):
        ix = rs.randint(0, len(y), len(y))
        if 0 < y[ix].sum() < len(y):
            cs.append(LogisticRegression(C=1e6, max_iter=1000).fit(X[ix], y[ix]).coef_[0])
    cs = np.array(cs)
    for i, nm in enumerate(["overlap_z", "gold_ooc", "clip_z"]):
        p = min(1.0, 2 * min((cs[:, i] <= 0).mean(), (cs[:, i] >= 0).mean()))
        out[nm] = (float(base[i]), float(np.percentile(cs[:, i], 2.5)), float(np.percentile(cs[:, i], 97.5)), p)
    return out


AU, LG, QT, miss = [], [], [], []
for DS in ["VERITE", "MMFB"]:
    feat = load(f"{Sdir(DS)}/verite_stage1_features_test.jsonl")
    ov = {}
    for k, e in load(f"{Sdir(DS)}/retrieved_evidence_brave_q4_k10_test.jsonl").items():
        ct = toks(feat.get(k, {}).get("claim")); evs = (e.get("evidence") or [])[:5]
        et = set().union(*[toks(x.get("title")) | toks(x.get("snippet")) for x in evs] or [set()])
        ov[k] = len(ct & et) / len(ct) if ct else np.nan
    for prompt in ["unified", "original"]:
        for M, (t, kd) in TAGS.items():
            ns, nr = bases(DS, t, kd, prompt)
            for cal, suf in [("uncalibrated", "_reparsed"), ("calibrated", "_calp_reparsed")]:
                S, R = load(f"{ns}{suf}.jsonl"), load(f"{nr}{suf}.jsonl")
                if S is None or R is None:
                    miss.append(f"{prompt} {DS} {M} {cal}"); continue
                ids = sorted(k for k in S if k in R and feat.get(k, {}).get("label") in LID)
                g = np.array([float(feat[k]["label"] == OOC) for k in ids])
                clip = np.array([float(feat[k]["clip_similarity_raw"]) if feat[k].get("clip_similarity_raw") is not None else np.nan for k in ids])
                o = np.array([ov.get(k, np.nan) for k in ids])
                s = np.array([S[k].get("pred_label") for k in ids])
                r_raw = np.array([R[k].get("pred_label") for k in ids]); r = np.where(np.isin(r_raw, L), r_raw, s)
                yr, ys = (r == OOC).astype(float), (s == OOC).astype(float)
                a = dict(prompt=prompt, calib=cal, dataset=DS, verifier=M, n=len(ids), rag_ooc_rate=round(yr.mean(), 3),
                         RAG_lowOverlap=auc(yr, -o), RAG_goldOOC=auc(yr, g), RAG_lowCLIP=auc(yr, -clip),
                         noRAG_goldOOC=auc(ys, g), noRAG_lowCLIP=auc(ys, -clip))
                a["overlap_top"] = bool(a["RAG_lowOverlap"] > max(a["RAG_goldOOC"], a["RAG_lowCLIP"]))
                AU.append(a)
                if cal == "uncalibrated":
                    yl = (r_raw == OOC).astype(float); A = np.c_[yl, o, g, clip]; A = A[~np.isnan(A).any(1)]
                    fit = logit(A[:, 0], A[:, 1:])
                    LG.append(dict(prompt=prompt, dataset=DS, verifier=M, n=len(A), n_pred_ooc=int(A[:, 0].sum()), **fit))
                m = ~np.isnan(o)
                q = pd.qcut(pd.Series(o[m]).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).values
                for qi in range(1, 6):
                    sel = q == qi
                    for gname, gv in [("gold-OOC", 1.0), ("gold-not-OOC", 0.0)]:
                        ss = sel & (g[m] == gv)
                        QT.append(dict(prompt=prompt, calib=cal, dataset=DS, verifier=M, quintile=qi, group=gname, n=int(ss.sum()),
                                       overlap_mean=round(float(o[m][sel].mean()), 3), p_rag_ooc=round(float(yr[m][ss].mean()), 3) if ss.sum() else np.nan))
for x in miss:
    print("[missing]", x)
AUd = pd.DataFrame(AU); LGd = pd.DataFrame(LG); QTd = pd.DataFrame(QT)
AUd.to_csv(OUT / "H_auroc.csv", index=False); QTd.to_csv(OUT / "H_quintile.csv", index=False)
LGd.assign(**{c: LGd[c].astype(str) for c in ["overlap_z", "gold_ooc", "clip_z"]}).to_csv(OUT / "H_logit.csv", index=False)
COLS = ["RAG_lowOverlap", "RAG_goldOOC", "RAG_lowCLIP", "noRAG_goldOOC", "noRAG_lowCLIP"]

for prompt in ["unified", "original"]:
    for cal in ["uncalibrated", "calibrated"]:
        d = AUd[(AUd.prompt == prompt) & (AUd.calib == cal)]
        if not len(d):
            continue
        print(f"\n===== [1] OOC decision AUROC | {prompt} prompt | {cal} predictions")
        print(d[["dataset", "verifier", "rag_ooc_rate"] + COLS + ["overlap_top"]].round(3).to_string(index=False))
        print("  Range: " + " | ".join(f"{c} {d[c].min():.3f}–{d[c].max():.3f}" for c in COLS))
        bad = d[~d.overlap_top]
        print(f"  Settings where low overlap has the highest AUROC: {int(d.overlap_top.sum())}/{len(d)}"
              + (f"  (exceptions: {', '.join(bad.dataset + ' ' + bad.verifier)})" if len(bad) else ""))

f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}] p={t[3]:.3g}"
for prompt in ["unified", "original"]:
    d = LGd[LGd.prompt == prompt]
    if not len(d):
        continue
    print(f"\n===== [2] Logistic regression | {prompt} prompt | uncalibrated: RAG OOC decision ~ overlap (z) + gold OOC + CLIP(z)")
    print(pd.DataFrame([dict(dataset=r.dataset, verifier=r.verifier, n=r.n, n_pred_ooc=r.n_pred_ooc, overlap_z=f(r.overlap_z),
                             gold_ooc=f(r.gold_ooc), clip_z=f(r.clip_z)) for r in d.itertuples()]).to_string(index=False))
    neg = sum(r.overlap_z[2] < 0 for r in d.itertuples()); gpos = sum(r.gold_ooc[1] > 0 for r in d.itertuples())
    cneg = sum(r.clip_z[2] < 0 for r in d.itertuples())
    print(f"  overlap coefficient significantly negative: {neg}/{len(d)} | gold OOC coefficient significantly positive: {gpos}/{len(d)} "
          f"({', '.join(r.dataset + ' ' + r.verifier for r in d.itertuples() if r.gold_ooc[1] > 0)}) | CLIP coefficient significantly negative: {cneg}/{len(d)}")

print("\n===== [3] Overlap-quantile P(RAG predicts OOC) | unified prompt | uncalibrated (1 = lowest overlap). Cells: gold-OOC / gold-not-OOC")
d = QTd[(QTd.prompt == "unified") & (QTd.calib == "uncalibrated")]
if len(d):
    pv = d.pivot_table(index=["dataset", "verifier"], columns=["quintile", "group"], values="p_rag_ooc", sort=False)
    out = pd.DataFrame({f"Q{q}": [f"{a:.2f} / {b:.2f}" for a, b in zip(pv[(q, 'gold-OOC')], pv[(q, 'gold-not-OOC')])] for q in range(1, 6)}, index=pv.index)
    print(out.to_string())
    mo = d.groupby(["dataset", "quintile"]).overlap_mean.first().unstack()
    print("  Mean overlap by quantile:\n" + mo.round(3).to_string())

print("\n===== Comparison against original prompt (uncalibrated, per-setting AUROC unified − original)")
u = AUd[(AUd.prompt == "unified") & (AUd.calib == "uncalibrated")].set_index(["dataset", "verifier"])
o = AUd[(AUd.prompt == "original") & (AUd.calib == "uncalibrated")].set_index(["dataset", "verifier"])
if len(u) and len(o):
    print((u[COLS] - o[COLS]).round(3).to_string())
    for cal in ["uncalibrated", "calibrated"]:
        uu = AUd[(AUd.prompt == "unified") & (AUd.calib == cal)]; oo = AUd[(AUd.prompt == "original") & (AUd.calib == cal)]
        print(f"  {cal}: settings where low overlap ranks highest unified {int(uu.overlap_top.sum())}/{len(uu)}, original {int(oo.overlap_top.sum())}/{len(oo)}")
    ch = [f"{i[0]} {i[1]}" for i in u.index if i in o.index and u.loc[i, "overlap_top"] != o.loc[i, "overlap_top"]]
    print("  settings with a changed top AUROC predictor(uncalibrated): " + (", ".join(ch) if ch else "none"))

d = AUd[(AUd.prompt == "unified") & (AUd.calib == "uncalibrated")]
k = int(d.overlap_top.sum())
if len(d) == 12:
    print(f"\n[Recorded analysis H criterion] unified·uncalibrated, settings where low overlap has the highest AUROC {k}/12 → {'HH supported' if k >= 10 else 'HH not supported'}")
else:
    print(f"\n[Recorded analysis H criterion] Pending: only {len(d)}/12 available")
