"""Calibrate class probabilities using development-set predictions."""
import argparse, json
from pathlib import Path
import numpy as np

LABELS = ["true", "miscaptioned", "out-of-context"]
LID = {l: i for i, l in enumerate(LABELS)}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def mf1(g, p):
    f = 0.0
    for c in range(3):
        tp = np.sum((g == c) & (p == c)); d = np.sum(g == c) + np.sum(p == c)
        f += 0 if d == 0 else 2 * tp / d
    return f / 3


def probs(rows):
    return np.array([[r["p_true"], r["p_mis"], r["p_ooc"]] for r in rows], float)


def gold(rows):
    return np.array([LID.get(r.get("gold_label"), -1) for r in rows])


def greedy(rows):
    return np.array([LID.get(r.get("pred_label"), 3) for r in rows])


def dist(p):
    c = np.bincount(p, minlength=4)[:3] / len(p)
    return "T/M/O=" + "/".join(f"{x:.2f}" for x in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dev", required=True)
    ap.add_argument("--base_test", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--json_out", required=True)
    a = ap.parse_args()

    R = {s: [r for r in load(f"{b}_scored.jsonl") if "p_true" in r] for s, b in [("dev", a.base_dev), ("test", a.base_test)]}
    P = {s: probs(R[s]) for s in R}; G = {s: gold(R[s]) for s in R}

    prior = P["dev"].mean(0)
    grid = np.round(np.arange(-3, 3.0001, 0.1), 2)
    best = None
    lp = np.log(P["dev"] + 1e-12)
    for bm in grid:
        for bo in grid:
            pr = np.argmax(lp + np.array([0, bm, bo]), 1)
            key = (round(mf1(G["dev"], pr), 6), -(abs(bm) + abs(bo)))
            if best is None or key > best[0]:
                best = (key, np.array([0.0, bm, bo]))
    bias = best[1]
    methods = {"calp": lambda p: p / prior, "calb": lambda p: p * np.exp(bias)}

    res = dict(name=a.name, prior=prior.tolist(), bias=bias.tolist(), n_dev=len(R["dev"]), n_test=len(R["test"]))
    print(f"\n===== label calibration: {a.name}  | dev prior T/M/O={np.round(prior, 3).tolist()} | bias(log)={bias.tolist()}")
    print(f"{'split':<6}{'greedy':>9}{'argmax':>9}{'prior':>9}{'bias':>9}   Prediction distribution: greedy → prior → calibrated")
    for s in ["dev", "test"]:
        g = G[s]; out = {"greedy": mf1(g, greedy(R[s])), "argmax": mf1(g, P[s].argmax(1))}
        preds = {}
        for m, fn in methods.items():
            q = fn(P[s]); q = q / q.sum(1, keepdims=True); preds[m] = (q.argmax(1), q.max(1))
            out[m] = mf1(g, preds[m][0])
        res[s] = out
        print(f"{s:<6}{out['greedy']:>9.4f}{out['argmax']:>9.4f}{out['calp']:>9.4f}{out['calb']:>9.4f}   "
              f"{dist(greedy(R[s]))} → {dist(preds['calp'][0])} → {dist(preds['calb'][0])}")
        R[s + "_preds"] = preds
    for m in methods:
        dev_conf = np.sort(R["dev_preds"][m][1])
        for s, b in [("dev", a.base_dev), ("test", a.base_test)]:
            lab, conf = R[s + "_preds"][m]
            with open(f"{b}_{m}_reparsed.jsonl", "w", encoding="utf-8") as fo:
                for r, y, c in zip(R[s], lab, conf):
                    q = float(np.searchsorted(dev_conf, c, side="right") / len(dev_conf))
                    fo.write(json.dumps(dict(r, pred_label_greedy=r.get("pred_label"), pred_label=LABELS[y],
                                             confidence_raw=float(c), confidence=q), ensure_ascii=False) + "\n")
    Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json_out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
