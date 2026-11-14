"""Evaluate class-aware retrieval triggering."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import build_frame, evaluate, apply_policy, T_GRID, LABELS

LID = {l: i for i, l in enumerate(LABELS)}


def fast_macro_f1(g, p):
    f = 0.0
    for c in range(3):
        tp = np.sum((g == c) & (p == c)); fp = np.sum((g != c) & (p == c)); fn = np.sum((g == c) & (p != c))
        d = 2 * tp + fp + fn
        f += 0 if d == 0 else 2 * tp / d
    return f / 3


def to_int(arr):
    return np.array([LID.get(x, 3) for x in arr])


def class_aware_trigger(df, t):
    return (df.slm.values != "out-of-context") & (df.c_s.values < t)


def conf_trigger(df, t):
    return df.c_s.values < t


def select(df, fn, mode, lam=0.0):
    best = None
    for t in list(T_GRID) + [1.01]:
        m, _ = evaluate(df, fn(df, t), mode)
        key = (m["macro_f1"] - lam * m["trigger_rate"], m["macro_f1"], -m["trigger_rate"])
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    for k in ["slm_dev", "slm_test", "rag_dev", "rag_test", "feat_dev", "feat_test", "ev_dev", "ev_test"]:
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_rand", type=int, default=20)
    ap.add_argument("--lam", type=float, default=0.0, help="0=performance; 0.05=balance")
    a = ap.parse_args()
    dev, _, _ = build_frame(a.slm_dev, a.rag_dev, a.feat_dev, a.ev_dev)
    test, _, _ = build_frame(a.slm_test, a.rag_test, a.feat_test, a.ev_test)
    g = to_int(test.gold.values); n = len(test)
    out = {"n_dev": len(dev), "n_test": n, "lam": a.lam}

    for mode in ["gate", "overwrite"]:
        t_ca = select(dev, class_aware_trigger, mode, a.lam)
        t_cf = select(dev, conf_trigger, mode, a.lam)
        trig = {
            "slm_only": np.zeros(n, bool),
            "always": np.ones(n, bool),
            f"confidence(t={t_cf})": conf_trigger(test, t_cf),
            f"class_aware(t={t_ca})": class_aware_trigger(test, t_ca),
            "oracle": test.slm.values != test.gold.values,
        }
        preds = {k: to_int(apply_policy(test, v, mode)[0]) for k, v in trig.items()}
        if mode == "overwrite":
            preds["always"] = to_int(test.rag.values)
        rate_ca = trig[f"class_aware(t={t_ca})"].mean()
        rng = np.random.RandomState(0)
        rand_trigs = [rng.rand(n) < rate_ca for _ in range(a.n_rand)]
        rand_preds = [to_int(apply_policy(test, t, mode)[0]) for t in rand_trigs]

        rows = []
        for k, p in preds.items():
            m, _ = evaluate(test, trig[k], mode, always_overwrite=(mode == "overwrite" and k == "always"))
            rows.append(dict(method=k, macro_f1=m["macro_f1"], f1_T=m["f1_T"], f1_M=m["f1_M"], f1_OOC=m["f1_OOC"],
                             acc=m["acc"], trigger_rate=m["trigger_rate"], calls=m["calls"]))
        rf = [fast_macro_f1(g, p) for p in rand_preds]
        rows.append(dict(method=f"random(rate={rate_ca:.3f},{a.n_rand}seeds)", macro_f1=float(np.mean(rf)),
                         macro_f1_std=float(np.std(rf)), trigger_rate=float(np.mean([t.mean() for t in rand_trigs]))))
        tab = pd.DataFrame(rows)

        ca = preds[f"class_aware(t={t_ca})"]
        bs = np.random.RandomState(1)
        comps = {"random": None, "always": preds["always"], "slm_only": preds["slm_only"],
                 f"confidence(t={t_cf})": preds[f"confidence(t={t_cf})"]}
        diffs = {k: [] for k in comps}
        for _ in range(a.n_boot):
            idx = bs.randint(0, n, n); gi = g[idx]; f_ca = fast_macro_f1(gi, ca[idx])
            for k, p in comps.items():
                f_o = np.mean([fast_macro_f1(gi, rp[idx]) for rp in rand_preds]) if k == "random" else fast_macro_f1(gi, p[idx])
                diffs[k].append(f_ca - f_o)
        sig = {}
        for k, d in diffs.items():
            d = np.array(d)
            sig[k] = dict(mean_diff=float(d.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                          p_le_0=float((d <= 0).mean()))
        out[mode] = dict(t_class_aware=t_ca, t_confidence=t_cf, table=tab.round(4).to_dict("records"), class_aware_minus=sig)

    t = test
    ooc = t[t.gold == "out-of-context"]; mis = t[t.gold == "miscaptioned"]; tru = t[t.gold == "true"]
    out["mechanism"] = dict(
        ooc_rag_pred_dist=ooc.rag.value_counts(normalize=True).round(3).to_dict(),
        ooc_rag_true_with_supports=round(float(((ooc.rag == "true") & (ooc.support == "supports")).mean()), 3),
        ooc_slm_correct_then_rag_wrong=round(float(((ooc.slm == ooc.gold) & (ooc.rag != ooc.gold)).sum() / max((ooc.slm == ooc.gold).sum(), 1)), 3),
        mis_slm_wrong_then_rag_right=round(float(((mis.slm != mis.gold) & (mis.rag == mis.gold)).sum() / max((mis.slm != mis.gold).sum(), 1)), 3),
        true_slm_wrong_then_rag_right=round(float(((tru.slm != tru.gold) & (tru.rag == tru.gold)).sum() / max((tru.slm != tru.gold).sum(), 1)), 3),
    )
    out["verifier"] = dict(
        slm_confusion=pd.crosstab(t.gold, t.slm).to_dict("index"),
        rag_confusion=pd.crosstab(t.gold, t.rag).to_dict("index"),
        slm_pred_dist=t.slm.value_counts(normalize=True).round(3).to_dict(),
        c_s_zero=int((t.c_s == 0).sum()), c_s_unique=int(t.c_s.nunique()),
        slm_acc_by_pred={k: round(float(v), 3) for k, v in t.assign(ok=(t.slm == t.gold)).groupby("slm").ok.mean().items()},
    )
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    for mode in ["gate", "overwrite"]:
        o = out[mode]
        print(f"\n===== [{mode}] selected on dev: class_aware t={o['t_class_aware']}, confidence t={o['t_confidence']}")
        print(pd.DataFrame(o["table"]).to_string(index=False))
        for k, s in o["class_aware_minus"].items():
            print(f"  class_aware − {k:<22} {s['mean_diff']:+.4f}  95%CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  p={s['p_le_0']:.3f}")
    print("\n===== mechanism:", json.dumps(out["mechanism"], ensure_ascii=False))
    v = out["verifier"]
    print("===== No-RAG label distribution:", v["slm_pred_dist"], "| c_s=0:", v["c_s_zero"], "| accuracy by predicted label:", v["slm_acc_by_pred"])
    print("SLM confusion (rows=gold labels):"); print(pd.DataFrame(v["slm_confusion"]).T.to_string())
    print("RAG confusion (rows=gold labels):"); print(pd.DataFrame(v["rag_confusion"]).T.to_string())


if __name__ == "__main__":
    main()
