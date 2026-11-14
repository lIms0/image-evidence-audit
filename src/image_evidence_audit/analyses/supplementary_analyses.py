"""Additional calibration, confidence, leakage, and OOC analyses."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import build_frame, apply_policy, select_t, conf_trigger, T_GRID, is_fc, group_of
from image_evidence_audit.analyses.ooc_vs_overlap import toks

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
LABELS = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(LABELS)}
OOC = "out-of-context"
B = 10000
OUT = Path("outputs/revision"); OUT.mkdir(parents=True, exist_ok=True)
MODELS = {
    "Llama-3.2-3B": ("slm_only/llama32_3b_slm_only_confidence_{sp}_v2", "always_rag/llama32_3b_always_rag_confidence_{sp}_gemini{v}_v2"),
    "Llama-3.1-8B": ("slm_only/llama31_8b_slm_only_confidence_{sp}_v2", "always_rag/llama31_8b_always_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen2.5-VL-3B": ("vlm_only/qwen25vl_3b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen25vl_3b_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen2.5-VL-7B": ("vlm_only/qwen25vl_7b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen25vl_7b_rag_confidence_{sp}_gemini{v}_v2"),
    "Qwen3-VL-8B": ("vlm_only/qwen3vl_8b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen3vl_8b_rag_confidence_{sp}_gemini{v}_v2"),
    "InternVL3.5-8B": ("vlm_only/internvl35_8b_vlm_only_confidence_{sp}_v2", "vlm_rag/internvl35_8b_rag_confidence_{sp}_gemini{v}_v2"),
}


def Odir(DS): return f"outputs/{DS}/full_usable/main_comparison"
def Sdir(DS): return f"data/{DS}/processed/full_usable/splits_gemini"
def feat_p(DS, sp): return f"{Sdir(DS)}/verite_stage1_features_{sp}.jsonl"
def ev_p(DS, sp, v=""): return f"{Sdir(DS)}/retrieved_evidence_brave_q4_k10_{sp}{v}.jsonl"
def sid(r): return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else None


def to_int(a): return np.array([LID.get(x, 3) for x in a])


def stats(g, p):
    return np.concatenate([np.stack([(g == c) & (p == c), g == c, p == c], 1) for c in range(3)], 1).astype(float)


def f1_from(S):
    f = 0
    for c in range(3):
        tp, gc, pc = S[..., 3 * c], S[..., 3 * c + 1], S[..., 3 * c + 2]
        d = gc + pc
        f = f + np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0)
    return f / 3


def mf1(g, p): return float(f1_from(stats(g, p).sum(0)))


def boot(g, A, Bv, groups, seed=1):
    A = A if isinstance(A, list) else [A]; Bv = Bv if isinstance(Bv, list) else [Bv]
    ug, gi = np.unique(np.asarray(groups).astype(str), return_inverse=True); G = len(ug)
    W = np.random.RandomState(seed).multinomial(G, np.full(G, 1 / G), size=B).astype(float)

    def agg(preds):
        est, bs = 0.0, 0.0
        for p in preds:
            S = np.zeros((G, 9)); np.add.at(S, gi, stats(g, p))
            est += float(f1_from(S.sum(0))); bs = bs + f1_from(W @ S)
        return est / len(preds), bs / len(preds)
    ea, ba = agg(A); eb, bb = agg(Bv); d = ba - bb
    return ea - eb, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def fmt(t): return f"{t[0]:+.4f} [{t[1]:+.3f},{t[2]:+.3f}] p={t[3]:.4f}"


def show(title, rows, name):
    df = pd.DataFrame(rows); df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n===== {title}"); print(df.round(4).to_string(index=False) if len(df) else "(no results)")
    return df


def dist(a):
    a = pd.Series(list(a)); n = len(a)
    return "/".join(f"{(a == l).mean():.2f}" for l in LABELS) + (f" (invalid {(~a.isin(LABELS)).sum()})" if (~a.isin(LABELS)).any() else "")


# ---------------------------------------------------------------- E3, E4: Llama-3.2-3B v1 / v2
def frames(DS, slm_b, rag_b, v=""):
    O = Odir(DS); ps = {}
    for sp in ["dev", "test"]:
        s = f"{O}/{slm_b.format(sp=sp)}_reparsed.jsonl"; r = f"{O}/{rag_b.format(sp=sp, v=v)}_reparsed.jsonl"
        if not (Path(s).exists() and Path(r).exists()):
            return None
        ps[sp] = build_frame(s, r, feat_p(DS, sp), ev_p(DS, sp, v))[0]
    return ps["dev"], ps["test"]


def class_aware_trigger(df, t): return (df.slm.values != OOC) & (df.c_s.values < t)


def select(df, fn, mode):
    best = None
    for t in list(T_GRID) + [1.01]:
        p = to_int(apply_policy(df, fn(df, t), mode)[0]); m = mf1(to_int(df.gold.values), p); tr = fn(df, t).mean()
        key = (m, m, -tr)
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def routing_rows(tag, DS, dev, test, with_class_aware=True):
    g = to_int(test.gold.values); n = len(test); grp = test.group.values; rows = []
    slm = to_int(test.slm.values)
    for mode in ["gate", "overwrite"]:
        t_cf = select_t(dev, 0.0, T_GRID) if mode == "gate" else select(dev, conf_trigger, mode)
        trig = conf_trigger(test, t_cf); rate = trig.mean()
        conf = to_int(apply_policy(test, trig, mode)[0])
        alw = to_int(apply_policy(test, np.ones(n, bool), mode)[0]) if mode == "gate" else to_int(test.rag.values)
        rnd = [to_int(apply_policy(test, np.random.RandomState(sd).rand(n) < rate, mode)[0]) for sd in range(10)]
        r = dict(setting=tag, dataset=DS, accept=mode, t=t_cf, trigger_rate=round(float(rate), 3), slm=mf1(g, slm), always=mf1(g, alw),
                 random=float(np.mean([mf1(g, p) for p in rnd])), confidence=mf1(g, conf),
                 conf_minus_random=fmt(boot(g, conf, rnd, grp)), conf_minus_always=fmt(boot(g, conf, alw, grp)),
                 conf_minus_slm=fmt(boot(g, conf, slm, grp)))
        if with_class_aware:
            t_ca = select(dev, class_aware_trigger, mode); tc = class_aware_trigger(test, t_ca)
            ca = to_int(apply_policy(test, tc, mode)[0]); rng = np.random.RandomState(0)
            rnd2 = [to_int(apply_policy(test, rng.rand(n) < tc.mean(), mode)[0]) for _ in range(20)]
            r.update(t_ca=t_ca, ca_trigger_rate=round(float(tc.mean()), 3), class_aware=mf1(g, ca),
                     ca_minus_random=fmt(boot(g, ca, rnd2, grp)), ca_minus_slm=fmt(boot(g, ca, slm, grp)))
        rows.append(r)
    return rows


e3, e4 = [], []
for DS in ["VERITE", "MMFB"]:
    for ver, slm_b, rag_b in [("v1", "slm_only/llama32_3b_slm_only_confidence_{sp}" + ("_rerun" if DS == "VERITE" else ""), "always_rag/llama32_3b_always_rag_confidence_{sp}_gemini{v}"),
                              ("v2", *MODELS["Llama-3.2-3B"])]:
        fr = frames(DS, slm_b, rag_b)
        if fr is None:
            print(f"[E3] skip: {DS} {ver} missing files"); continue
        dev, test = fr; g = to_int(test.gold.values)
        raw_s = load(f"{Odir(DS)}/{slm_b.format(sp='test')}_reparsed.jsonl")
        e3.append(dict(dataset=DS, prompt=ver, n=len(test), c_s_eq_0=int(sum(float(r.get("confidence") or 0) == 0 for r in raw_s)),
                       c_s_unique=int(test.c_s.nunique()), slm_pred_TMO=dist(test.slm), rag_pred_TMO=dist(test.rag),
                       slm_f1=mf1(g, to_int(test.slm.values)), always_rag_f1=mf1(g, to_int(test.rag.values))))
        e4 += routing_rows(f"Llama-3.2-3B {ver}", DS, dev, test)
show("E3. v1/v2 prompt effect (Llama-3.2-3B, test, uncalibrated)", e3, "E3_v1_v2")
show("E3/E4. routing comparison, group-level CI (Llama-3.2-3B, verbalized confidence, t selected on dev, random uses matched trigger rate)", e4, "E4_routing_group_ci")

e4b = []
for DS in ["VERITE", "MMFB"]:
    for M, (sb, rb) in MODELS.items():
        for v in ["", "_nofc"]:
            fr = frames(DS, sb + "_calp", rb + "_calp", v)
            if fr is None:
                continue
            dev, test = fr; g = to_int(test.gold.values); slm = to_int(test.slm.values)
            t_ca = select(dev, class_aware_trigger, "overwrite"); tc = class_aware_trigger(test, t_ca)
            ca = to_int(apply_policy(test, tc, "overwrite")[0])
            e4b.append(dict(dataset=DS, verifier=M, evidence=v[1:] or "real", t=t_ca, trigger_rate=round(float(tc.mean()), 3),
                            slm_cal=mf1(g, slm), class_aware=mf1(g, ca), ca_minus_slm=fmt(boot(g, ca, slm, test.group.values))))
show("E4. class-aware routing − calibrated No-RAG (calp, overwrite, group-level CI)", e4b, "E4_class_aware_cal")

def overlap_map(DS, v=""):
    feat = {sid(r): r for r in load(feat_p(DS, "test"))}; ov = {}; nev = {}
    for e in load(ev_p(DS, "test", v)):
        k = sid(e); ct = toks(feat.get(k, {}).get("claim")); evs = (e.get("evidence") or [])[:5]
        et = set().union(*[toks(x.get("title")) | toks(x.get("snippet")) for x in evs] or [set()])
        ov[k] = len(ct & et) / len(ct) if ct else np.nan; nev[k] = len(evs)
    return feat, ov, nev


e5, e7, e7b, e8 = [], [], [], []
try:
    import statsmodels.api as sm
except Exception:
    sm = None
for DS in ["VERITE", "MMFB"]:
    feat, ov, nev = overlap_map(DS); O = Odir(DS)
    for M, (sb, rb) in MODELS.items():
        # E5
        R = load(f"{O}/{rb.format(sp='test', v='')}_reparsed.jsonl")
        if R:
            rows = [(float(r.get("pred_label") == OOC), ov.get(sid(r), np.nan), float(feat[sid(r)].get("label") == OOC),
                     float(feat[sid(r)].get("clip_similarity_raw")) if feat[sid(r)].get("clip_similarity_raw") is not None else np.nan)
                    for r in R if sid(r) in feat]
            A = np.array(rows, float); A = A[~np.isnan(A).any(1)]
            y = A[:, 0]; X = A[:, 1:].copy()
            for j in (0, 2):
                X[:, j] = (X[:, j] - X[:, j].mean()) / (X[:, j].std() or 1.0)
            row = dict(dataset=DS, verifier=M, n=len(y), n_pred_ooc=int(y.sum()))
            try:
                if sm is None:
                    raise RuntimeError("statsmodels unavailable")
                fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200); ci = fit.conf_int()
                for i, nm in enumerate(["overlap_z", "gold_ooc", "clip_z"], start=1):
                    row[nm] = f"{fit.params[i]:+.2f} [{ci[i][0]:+.2f},{ci[i][1]:+.2f}]"
            except Exception as ex:
                from sklearn.linear_model import LogisticRegression
                rs = np.random.RandomState(0); cs = []
                for _ in range(500):
                    ix = rs.randint(0, len(y), len(y))
                    if 0 < y[ix].sum() < len(y):
                        cs.append(LogisticRegression(C=1e6, max_iter=500).fit(X[ix], y[ix]).coef_[0])
                cs = np.array(cs); pt = LogisticRegression(C=1e6, max_iter=500).fit(X, y).coef_[0]
                for i, nm in enumerate(["overlap_z", "gold_ooc", "clip_z"]):
                    row[nm] = f"{pt[i]:+.2f} [{np.percentile(cs[:, i], 2.5):+.2f},{np.percentile(cs[:, i], 97.5):+.2f}]"
                row["note"] = f"bootstrap CI ({type(ex).__name__})"
            e5.append(row)
        Sd, St = load(f"{O}/{sb.format(sp='dev')}_scored.jsonl"), load(f"{O}/{sb.format(sp='test')}_scored.jsonl")
        if not (Sd and St):
            continue
        P = lambda rows: np.array([[r["p_true"], r["p_mis"], r["p_ooc"]] for r in rows], float)
        Sd = [r for r in Sd if "p_true" in r]; St = {sid(r): r for r in St if "p_true" in r}
        prior_s = P(Sd).mean(0)
        for v in ["", "_nofc"]:
            Rd, Rt = load(f"{O}/{rb.format(sp='dev', v=v)}_scored.jsonl"), load(f"{O}/{rb.format(sp='test', v=v)}_scored.jsonl")
            if not (Rd and Rt):
                continue
            Rd = [r for r in Rd if "p_true" in r]; Rt = {sid(r): r for r in Rt if "p_true" in r}
            prior_r = P(Rd).mean(0)
            ids = sorted(k for k in St if k in Rt and St[k].get("gold_label") in LID)
            g = np.array([LID[St[k]["gold_label"]] for k in ids]); grp = np.array([group_of(k, feat.get(k, {})) for k in ids])
            Ps, Pr = P([St[k] for k in ids]), P([Rt[k] for k in ids])
            s_cal = (Ps / prior_s).argmax(1); r_sep = (Pr / prior_r).argmax(1); r_com = (Pr / prior_s).argmax(1)
            ev = v[1:] or "real"
            e7.append(dict(dataset=DS, verifier=M, evidence=ev, slm_cal=mf1(g, s_cal), rag_separate=mf1(g, r_sep), rag_common=mf1(g, r_com),
                           separate_minus_slm=fmt(boot(g, r_sep, s_cal, grp)), common_minus_slm=fmt(boot(g, r_com, s_cal, grp))))
            if v == "":
                def ece_brier(Pm):
                    Q = Pm / Pm.sum(1, keepdims=True); conf = Q.max(1); acc = (Q.argmax(1) == g).astype(float)
                    bins = np.minimum((conf * 10).astype(int), 9)
                    ece = sum((bins == b).mean() * abs(acc[bins == b].mean() - conf[bins == b].mean()) for b in range(10) if (bins == b).any())
                    return float(ece), float(((Q - np.eye(3)[g]) ** 2).sum(1).mean())
                for arm, Pm, pr in [("No-RAG", Ps, prior_s), ("Always-RAG(real)", Pr, prior_r)]:
                    a0, b0 = ece_brier(Pm); a1, b1 = ece_brier(Pm / pr)
                    e7b.append(dict(dataset=DS, verifier=M, arm=arm, ece_raw=a0, ece_calp=a1, brier_raw=b0, brier_calp=b1))
                n5 = np.array([nev.get(k, 0) for k in ids])
                for nm, m in [("no evidence", n5 == 0), ("at least one evidence item", n5 >= 1)]:
                    if m.sum() >= 20:
                        e8.append(dict(dataset=DS, verifier=M, subset=nm, n=int(m.sum()), slm_cal=mf1(g[m], s_cal[m]), rag_cal=mf1(g[m], r_sep[m]),
                                       always_minus_slm=fmt(boot(g[m], r_sep[m], s_cal[m], grp[m]))))
show("E5. RAG(real, uncalibrated) OOC predictions ~ overlap (z) + gold OOC + CLIP(z), logistic regression coefficients [95% CI]", e5, "E5_logit")
show("E7a. calibration sensitivity: separate calibration(calp) vs shared calibration(No-RAGdev mean applied to both conditions), Always − No-RAG", e7, "E7_common_calibration")
show("E7b. before/after calp ECE / Brier (test, based on label probabilities)", e7b, "E7_ece_brier")
show("E8. Always-RAG results by prompt evidence count; Always − No-RAG (calp, real evidence)", e8, "E8_evidence_count")

e9 = []
for DS in ["VERITE", "MMFB"]:
    nz = lambda r: " ".join(str(r.get("claim") or "").lower().split())
    dv, te = load(feat_p(DS, "dev")), load(feat_p(DS, "test"))
    dcap = {nz(r) for r in dv}; hit = [r for r in te if nz(r) in dcap]
    e9.append(dict(dataset=DS, n_dev=len(dv), n_test=len(te), test_caption_also_in_dev=len(hit),
                   by_label=json.dumps(pd.Series([r.get("label") for r in hit]).value_counts().to_dict()),
                   dev_test_group_overlap=len({group_of(sid(r), r) for r in dv} & {group_of(sid(r), r) for r in te})))
show("E9. exact caption overlap between dev/test", e9, "E9_split_overlap")

e6 = []
for DS in ["VERITE", "MMFB"]:
    real = {sid(e): e.get("evidence") or [] for e in load(ev_p(DS, "test"))}
    nofc = {sid(e): e.get("evidence") or [] for e in (load(ev_p(DS, "test", "_nofc")) or [])}
    full = np.array([len(v) for v in real.values()]); fc5 = [k for k, v in real.items() if any(is_fc(x.get("url")) for x in v[:5])]
    lost = [min(5, len(real[k])) - min(5, len(nofc.get(k, []))) for k in fc5]
    e6.append(dict(dataset=DS, n=len(real), full_list_mean=full.mean(), full_list_gt5=int((full > 5).sum()), full_list_max=int(full.max()),
                   n_fc_in_top5=len(fc5), fc_samples_with_fewer_evidence_in_nofc=int(sum(x > 0 for x in lost)),
                   mean_evidence_lost=float(np.mean(lost)) if lost else 0.0,
                   top5_mean_real=float(np.mean([min(5, len(v)) for v in real.values()])),
                   top5_mean_nofc=float(np.mean([min(5, len(v)) for v in nofc.values()])) if nofc else np.nan))
show("E6. Evidence counts after nofc filtering (top-5 re-filled from later results)", e6, "E6_nofc_counts")

feat = {sid(r): r for r in load(feat_p("VERITE", "test"))}
real = {sid(e): e.get("evidence") or [] for e in load(ev_p("VERITE", "test"))}
fc5 = sorted(k for k, v in real.items() if any(is_fc(x.get("url")) for x in v[:5]))
pick = [fc5[i] for i in np.random.RandomState(0).permutation(len(fc5))[:100]]
rows = [dict(sample_id=k, gold_label=feat[k].get("label"), claim=feat[k].get("claim"), rank=i + 1, url=x.get("url"),
             title=x.get("title"), snippet=x.get("snippet"), label_i_ii_iii="")
        for k in pick for i, x in enumerate(real[k][:5]) if is_fc(x.get("url"))]
pd.DataFrame(rows).to_csv(OUT / "E6a_leak_sample_100.csv", index=False)
print(f"\n===== E6a. sample for manual annotation: VERITE leakage samples {len(pick)} samples (of {len(fc5)}, seed 0), fact-check evidence items {len(rows)} items → {OUT / 'E6a_leak_sample_100.csv'}")
print("       Fill label_i_ii_iii with i (verdict stated), ii (same event without verdict), or iii (irrelevant).")
