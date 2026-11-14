"""Evaluate confidence scores for selective retrieval."""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

TAGS = {"_verbq": "confidence", "_maxpq": "conf_maxp", "_entq": "conf_negent"}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sid(r):
    return str(r.get("sample_id", r.get("id")))


def num(x):
    try:
        v = float(x); return v if np.isfinite(v) else None
    except Exception:
        return None


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def ece(conf, correct, bins=10):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dev", required=True, help="No-RAG development file stem; reads <base>_scored.jsonl")
    ap.add_argument("--base_test", required=True)
    ap.add_argument("--rag_test", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--json_out", required=True)
    a = ap.parse_args()

    D = {s: load(f"{b}_scored.jsonl") for s, b in [("dev", a.base_dev), ("test", a.base_test)]}
    rag = {sid(r): r.get("pred_label") for r in load(a.rag_test)}
    res = {"name": a.name}
    for tag, field in TAGS.items():
        dev_vals = np.sort([v for v in (num(r.get(field)) for r in D["dev"]) if v is not None])
        q = lambda v: None if v is None else float(np.searchsorted(dev_vals, v, side="right") / len(dev_vals))
        for split, b in [("dev", a.base_dev), ("test", a.base_test)]:
            with open(f"{b}{tag}_reparsed.jsonl", "w", encoding="utf-8") as fo:
                for r in D[split]:
                    if "logit_error" in r and field != "confidence":
                        continue
                    fo.write(json.dumps(dict(r, confidence_raw=r.get(field), confidence=q(num(r.get(field)))),
                                        ensure_ascii=False) + "\n")
        out = {}
        for split in ["dev", "test"]:
            rows = [r for r in D[split] if num(r.get(field)) is not None and r.get("pred_label")]
            c = np.array([num(r[field]) for r in rows])
            ok = np.array([r["pred_label"] == r.get("gold_label") for r in rows])
            out[f"AUROC_correct_{split}"] = auroc(ok, c)
            if split == "test":
                ben = np.array([(r["pred_label"] != r.get("gold_label")) and rag.get(sid(r)) == r.get("gold_label") for r in rows])
                out["AUROC_benefit_test"] = auroc(ben, -c)
                ok_e = ok if field == "confidence" else np.array([r.get("logit_pred") == r.get("gold_label") for r in rows])
                out["ECE_test"] = ece(c, ok_e)
                out["n_unique_test"] = int(len(np.unique(c)))
                out["top_value_share_test"] = float(np.max(np.unique(c, return_counts=True)[1]) / len(c))
                out["benefit_base_rate"] = float(ben.mean())
                out["n_test"] = len(rows)
        res[tag] = out
    sc = [r for r in D["test"] if "conf_maxp" in r]
    res["logit_pred_eq_greedy_test"] = float(np.mean([r["logit_pred"] == r.get("pred_label") for r in sc])) if sc else None
    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json_out).write_text(json.dumps(res, indent=2))
    print(f"\n===== confidence quality: {a.name}  (logit argmax = greedy fraction {res['logit_pred_eq_greedy_test']})")
    print(f"{'type':<8}{'AUROC_corr_dev':>16}{'AUROC_corr_test':>17}{'AUROC_benefit':>15}{'ECE':>8}{'uniq':>6}{'top%':>7}")
    for tag in TAGS:
        o = res[tag]
        print(f"{tag[1:]:<8}{o['AUROC_correct_dev']:>16.3f}{o['AUROC_correct_test']:>17.3f}{o['AUROC_benefit_test']:>15.3f}"
              f"{o['ECE_test']:>8.3f}{o['n_unique_test']:>6}{o['top_value_share_test']*100:>6.1f}%")


if __name__ == "__main__":
    main()
