"""Prepare and evaluate caption-matched True/OOC image-swap pairs."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
LABELS = ["true", "miscaptioned", "out-of-context"]; OOC = "out-of-context"
DS = "VERITE"; O = f"outputs/{DS}/full_usable/main_comparison"; S = f"data/{DS}/processed/full_usable/splits_gemini"
OUT = Path("outputs/revision"); OUT.mkdir(parents=True, exist_ok=True)
FEAT = f"{S}/verite_stage1_features_test.jsonl"; EV = f"{S}/retrieved_evidence_brave_q4_k10_test.jsonl"
SWAP_FEAT = f"{S}/verite_stage1_features_test_swapooc.jsonl"; SWAP_EV = f"{S}/retrieved_evidence_brave_q4_k10_test_swapT.jsonl"
MODELS = {
    "Llama-3.2-3B": ("slm_only/llama32_3b_slm_only_confidence_{sp}_v2", "always_rag/llama32_3b_always_rag_confidence_{sp}_gemini_v2", "llama32_3b"),
    "Llama-3.1-8B": ("slm_only/llama31_8b_slm_only_confidence_{sp}_v2", "always_rag/llama31_8b_always_rag_confidence_{sp}_gemini_v2", "llama31_8b"),
    "Qwen2.5-VL-3B": ("vlm_only/qwen25vl_3b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen25vl_3b_rag_confidence_{sp}_gemini_v2", "qwen25vl_3b"),
    "Qwen2.5-VL-7B": ("vlm_only/qwen25vl_7b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen25vl_7b_rag_confidence_{sp}_gemini_v2", "qwen25vl_7b"),
    "Qwen3-VL-8B": ("vlm_only/qwen3vl_8b_vlm_only_confidence_{sp}_v2", "vlm_rag/qwen3vl_8b_rag_confidence_{sp}_gemini_v2", "qwen3vl_8b"),
    "InternVL3.5-8B": ("vlm_only/internvl35_8b_vlm_only_confidence_{sp}_v2", "vlm_rag/internvl35_8b_rag_confidence_{sp}_gemini_v2", "internvl35_8b"),
}
B = 10000


def sid(r): return str(r.get("sample_id", r.get("id")))
def nz(r): return " ".join(str(r.get("claim") or "").lower().split())


def load(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else None


def pairs():
    feat = load(FEAT); tmap = {}
    for r in feat:
        if r.get("label") == "true":
            tmap.setdefault(nz(r), sid(r))
    return [(tmap[nz(r)], sid(r)) for r in feat if r.get("label") == OOC and nz(r) in tmap], feat


def prepare():
    pr, feat = pairs(); fmap = {sid(r): r for r in feat}; ev = {sid(e): e for e in load(EV)}
    n_ooc = sum(r.get("label") == OOC for r in feat)
    with open(SWAP_FEAT, "w", encoding="utf-8") as f:
        for t, o in pr:
            f.write(json.dumps(fmap[o], ensure_ascii=False) + "\n")
    with open(SWAP_EV, "w", encoding="utf-8") as f:
        for t, o in pr:
            e = dict(ev[t]); e["sample_id"] = fmap[o].get("sample_id", o)
            if "id" in e: e["id"] = fmap[o].get("id", o)
            e["swap_source_true_id"] = t
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (OUT / "pairs_test.json").write_text(json.dumps([dict(true_id=t, ooc_id=o) for t, o in pr], indent=1))
    same_img = sum(fmap[t].get("image_path") == fmap[o].get("image_path") for t, o in pr)
    print(f"{len(pr)} pairs ({len(pr) / n_ooc:.1%} of {n_ooc} test OOC samples), {len({t for t, _ in pr})} unique True partners, {same_img} identical-image paths")
    print("Saved:", SWAP_FEAT, SWAP_EV, OUT / "pairs_test.json")


def arm_stats(pt, po):
    return dict(flip=(pt != po).astype(float), both=((pt == "true") & (po == OOC)).astype(float),
                ooc_rec=(po == OOC).astype(float), true_rec=(pt == "true").astype(float))


def ci(x, W):
    d = W @ x / W.sum(1)
    return float(x.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def dci(x, y, W):
    d = W @ (x - y) / W.sum(1)
    return f"{(x - y).mean():+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}] p={min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())):.4f}"


def cal_swap(tag, rb):
    sw = load(f"{O}/swap/{tag}_rag_swap_test_scored.jsonl"); dv = load(f"{O}/{rb.format(sp='dev')}_scored.jsonl")
    if not (sw and dv):
        return None
    P = lambda rows: np.array([[r["p_true"], r["p_mis"], r["p_ooc"]] for r in rows if "p_true" in r], float)
    prior = P(dv).mean(0)
    return {sid(r): LABELS[int(np.argmax(np.array([r["p_true"], r["p_mis"], r["p_ooc"]]) / prior))] for r in sw if "p_true" in r}


def analyze():
    pr, _ = pairs(); n = len(pr)
    W = np.random.RandomState(1).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    for kind, suf in [("uncalibrated (greedy)", "_reparsed.jsonl"), ("calibrated (calp)", "_calp_reparsed.jsonl")]:
        rows = []
        for M, (sb, rb, tag) in MODELS.items():
            Sp = load(f"{O}/{sb.format(sp='test')}{suf}"); Rp = load(f"{O}/{rb.format(sp='test')}{suf}")
            if not (Sp and Rp):
                continue
            Sp = {sid(r): r.get("pred_label") for r in Sp}; Rp = {sid(r): r.get("pred_label") for r in Rp}
            if kind.startswith("uncalibrated"):
                sw = load(f"{O}/swap/{tag}_rag_swap_test_reparsed.jsonl"); sw = {sid(r): r.get("pred_label") for r in sw} if sw else None
            else:
                sw = cal_swap(tag, rb)
            g = lambda d, ids: np.array([str(d.get(k)) for k in ids])
            T = [t for t, _ in pr]; Oo = [o for _, o in pr]
            no = arm_stats(g(Sp, T), g(Sp, Oo)); nat = arm_stats(g(Rp, T), g(Rp, Oo))
            row = dict(verifier=M, n_pairs=n)
            for nm, a in [("NoRAG", no), ("RAG_own_ev", nat)]:
                for k in ["flip", "both", "ooc_rec"]:
                    m, lo, hi = ci(a[k], W); row[f"{nm}_{k}"] = f"{m:.3f} [{lo:.3f},{hi:.3f}]"
            row["flip: RAG_own_ev − NoRAG"] = dci(nat["flip"], no["flip"], W)
            if sw:
                sa = arm_stats(g(Rp, T), g(sw, Oo))
                for k in ["flip", "both", "ooc_rec"]:
                    m, lo, hi = ci(sa[k], W); row[f"RAG_swap_{k}"] = f"{m:.3f} [{lo:.3f},{hi:.3f}]"
                row["flip: RAG_swap − NoRAG"] = dci(sa["flip"], no["flip"], W)
                row["ooc_rec: RAG_swap − NoRAG"] = dci(sa["ooc_rec"], no["ooc_rec"], W)
            rows.append(row)
        df = pd.DataFrame(rows); df.to_csv(OUT / f"E2_pairs_{'raw' if kind.startswith('uncalibrated') else 'cal'}.csv", index=False)
        print(f"\n===== Experiment 2: caption-sharing True/OOC pairs, {kind} ({n} pairs, paired bootstrap {B} resamples)")
        print("  flip = fraction of label flips after image swap / both = fraction with correct labels for both images / ooc_rec = fraction of OOC images labeled OOC")
        print("  RAG_own_ev = each sample uses its own evidence / RAG_swap = keep True partner evidence and swap only the image")
        print(df.T.to_string(header=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); a = ap.parse_args()
    prepare() if a.prepare else analyze()
