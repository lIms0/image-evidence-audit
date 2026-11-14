"""Compute controlled paired bootstrap comparisons with Holm correction."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import is_fc

LABELS = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(LABELS)}
MODELS = {
    "Llama-3B": ("slm_only/llama32_3b_slm_only_confidence_test_v2", "always_rag/llama32_3b_always_rag_confidence_test_gemini{v}_v2"),
    "Llama-8B": ("slm_only/llama31_8b_slm_only_confidence_test_v2", "always_rag/llama31_8b_always_rag_confidence_test_gemini{v}_v2"),
    "Qwen2.5-VL-3B": ("vlm_only/qwen25vl_3b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_3b_rag_confidence_test_gemini{v}_v2"),
    "Qwen2.5-VL-7B": ("vlm_only/qwen25vl_7b_vlm_only_confidence_test_v2", "vlm_rag/qwen25vl_7b_rag_confidence_test_gemini{v}_v2"),
    "Qwen3-VL-8B": ("vlm_only/qwen3vl_8b_vlm_only_confidence_test_v2", "vlm_rag/qwen3vl_8b_rag_confidence_test_gemini{v}_v2"),
    "InternVL3.5-8B": ("vlm_only/internvl35_8b_vlm_only_confidence_test_v2", "vlm_rag/internvl35_8b_rag_confidence_test_gemini{v}_v2"),
}
B = 10000
OUT = Path("outputs/robustness"); OUT.mkdir(parents=True, exist_ok=True)


def sid(r):
    return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return {sid(r): r for r in map(json.loads, (l for l in open(p, encoding="utf-8") if l.strip()))} if p.exists() else None


def group_of(image_path, fallback):
    name = Path(str(image_path or "")).stem
    m = re.search(r"_(\d+)$", name)
    return m.group(1) if m else (name or fallback)


def stats(g, p):
    return np.concatenate([np.stack([(g == c) & (p == c), g == c, p == c], 1) for c in range(3)], 1).astype(float)


def f1_from(S):
    f = 0
    for c in range(3):
        tp, gc, pc = S[..., 3 * c], S[..., 3 * c + 1], S[..., 3 * c + 2]
        d = gc + pc
        f = f + np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0)
    return f / 3


def boot_diff(g, a, b, groups, seed=1):
    ug, gi = np.unique(groups, return_inverse=True); G = len(ug)
    Sa = np.zeros((G, 9)); Sb = np.zeros((G, 9))
    np.add.at(Sa, gi, stats(g, a)); np.add.at(Sb, gi, stats(g, b))
    W = np.random.RandomState(seed).multinomial(G, np.full(G, 1 / G), size=B).astype(float)
    d = f1_from(W @ Sa) - f1_from(W @ Sb)
    est = f1_from(Sa.sum(0)) - f1_from(Sb.sum(0))
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return est, np.percentile(d, 2.5), np.percentile(d, 97.5), p


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def ooc_prf(g, p):
    tp = ((g == 2) & (p == 2)).sum(); gc = (g == 2).sum(); pc = (p == 2).sum()
    return tp / max(gc, 1), tp / max(pc, 1), 2 * tp / max(gc + pc, 1)


inv_rows, fair_rows, fc_rows, ooc_rows, rp_rows = [], [], [], [], []
for DS in ["VERITE", "MMFB"]:
    O = f"outputs/{DS}/full_usable/main_comparison"; Sd = f"data/{DS}/processed/full_usable/splits_gemini"
    feat = load(f"{Sd}/verite_stage1_features_test.jsonl")
    cache = load(f"{Sd}/retrieved_evidence_brave_q4_k10_test.jsonl")
    fc_top5 = {k: int(any(is_fc(x.get("url")) for x in (e.get("evidence") or [])[:5])) for k, e in cache.items()}
    for M, (sb, rb) in MODELS.items():
        have_nofc = Path(f"{O}/{rb.format(v='_nofc')}_calp_reparsed.jsonl").exists()
        for v in ["", "_nofc"]:
            for kind, suf in [("raw", "_reparsed.jsonl"), ("cal", "_calp_reparsed.jsonl")]:
                S = load(f"{O}/{sb}{suf}"); R = load(f"{O}/{rb.format(v=v)}{suf}")
                if S is None or R is None:
                    continue
                ids = sorted(k for k in S if k in R and S[k].get("gold_label") in LID)
                g = np.array([LID[S[k]["gold_label"]] for k in ids])
                s = np.array([LID.get(S[k].get("pred_label"), 3) for k in ids])
                r = np.array([LID.get(R[k].get("pred_label"), 3) for k in ids])
                r_fb = np.where(r == 3, s, r)
                grp = np.array([group_of(feat.get(k, {}).get("image_path"), k) for k in ids]) if DS == "VERITE" else np.array(ids)
                ev = v[1:] or "real"
                e0, l0, h0, p0 = boot_diff(g, r, s, grp)
                e1, l1, h1, p1 = boot_diff(g, r_fb, s, grp)
                inv_rows.append(dict(dataset=DS, model=M, evidence=ev, calib=kind, n=len(ids),
                                     invalid_slm=int((s == 3).sum()), invalid_rag=int((r == 3).sum()),
                                     diff_invalid_wrong=e0, diff_invalid_to_slm=e1))
                if ev == "real":
                    rs_, ps_, fs_ = ooc_prf(g, s); rr_, pr_, fr_ = ooc_prf(g, r_fb)
                    ooc_rows.append(dict(dataset=DS, model=M, calib=kind, slm_ooc_recall=rs_, slm_ooc_prec=ps_, slm_ooc_f1=fs_,
                                         rag_ooc_recall=rr_, rag_ooc_prec=pr_, rag_ooc_f1=fr_, ooc_f1_change=fr_ - fs_))
                if ev == "real" and kind == "raw":
                    row = dict(dataset=DS, model=M, slm=f1_from(stats(g, s).sum(0)))
                    for vv in ["", "_shuf", "_empty"]:
                        Rv = load(f"{O}/{rb.format(v=vv)}{suf}")
                        if Rv is None:
                            continue
                        rv = np.array([LID.get(Rv.get(k, {}).get("pred_label"), 3) for k in ids]); rv = np.where(rv == 3, s, rv)
                        e_, l_, h_, _ = boot_diff(g, rv, s, grp)
                        nm = vv[1:] or "real"
                        row[nm] = f1_from(stats(g, rv).sum(0)); row[f"{nm}_minus_slm"] = f"{e_:+.4f} [{l_:+.3f},{h_:+.3f}]"
                    rp_rows.append(row)
                primary = kind == "cal" and (ev == "nofc" if have_nofc else ev == "real")
                fair_rows.append(dict(dataset=DS, model=M, evidence=ev, calib=kind, primary=primary, boot_unit="image_group" if DS == "VERITE" else "sample",
                                      n_units=len(np.unique(grp)), diff=e1, ci_lo=l1, ci_hi=h1, p=p1))
                if kind == "cal" and ev == "real" and have_nofc:
                    Rn = load(f"{O}/{rb.format(v='_nofc')}{suf}")
                    for sub in [0, 1]:
                        m = np.array([fc_top5.get(k, 0) == sub and k in Rn for k in ids])
                        if m.sum() < 20:
                            continue
                        rn = np.array([LID.get(Rn[k].get("pred_label"), 3) for k in np.array(ids)[m]])
                        rn = np.where(rn == 3, s[m], rn)
                        a1 = boot_diff(g[m], r_fb[m], s[m], grp[m]); a2 = boot_diff(g[m], rn, s[m], grp[m])
                        fc_rows.append(dict(dataset=DS, model=M, subset="fc_in_top5" if sub else "no_fc_in_top5", n=int(m.sum()),
                                            real_minus_slm=a1[0], real_ci=f"[{a1[1]:+.3f},{a1[2]:+.3f}]",
                                            nofc_minus_slm=a2[0], nofc_ci=f"[{a2[1]:+.3f},{a2[2]:+.3f}]"))

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
I = pd.DataFrame(inv_rows); I.to_csv(OUT / "invalid_rule.csv", index=False)
print("===== (1) Invalid RAG handling: count as wrong vs fall back to No-RAG (Always − SLM)")
print(I.round(4).to_string(index=False))

F = pd.DataFrame(fair_rows)
P = F[F.primary].copy(); P["p_holm"] = holm(P.p.values); P["sig_raw"] = np.where(P.p < .05, "*", ""); P["sig_holm"] = np.where(P.p_holm < .05, "*", "")
F = F.merge(P[["dataset", "model", "evidence", "calib", "p_holm", "sig_raw", "sig_holm"]], how="left")
F.to_csv(OUT / "fair_holm.csv", index=False)
print(f"\n===== (2) Controlled comparisons (12 settings; calibrated, invalid RAG falls back; bootstrap {B} resamples, VERITE=image-group resampling)")
print(P.drop(columns=["primary", "calib"]).round(4).to_string(index=False))

C = pd.DataFrame(fc_rows); C.to_csv(OUT / "fc_subset.csv", index=False)
print("\n===== (3) Comparisons stratified by fact-checking evidence (calibrated, Always − SLM)")
print(C.round(4).to_string(index=False))

Q = pd.DataFrame(ooc_rows); Q.to_csv(OUT / "ooc_detection.csv", index=False)
print("\n===== (4) OOC detection: No-RAG vs RAG with real evidence")
print(Q.round(3).to_string(index=False))
RP = pd.DataFrame(rp_rows); RP.to_csv(OUT / "reprompt.csv", index=False)
print("\n===== (5) Prompt effects (uncalibrated; invalid RAG falls back): No-RAG vs real/shuffled/empty evidence")
print(RP.round(4).to_string(index=False))
