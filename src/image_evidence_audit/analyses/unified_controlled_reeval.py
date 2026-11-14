"""Compare calibrated No-RAG and retrieval across six verifiers and two datasets."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
L = ["true", "miscaptioned", "out-of-context"]; LID = {l: i for i, l in enumerate(L)}; B = 10000
OUT = Path("outputs/revision"); OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"Llama-3.2-3B": ("llama32_3b", "txt"), "Llama-3.1-8B": ("llama31_8b", "txt"), "Qwen2.5-VL-3B": ("qwen25vl_3b", "vlm"),
        "Qwen2.5-VL-7B": ("qwen25vl_7b", "vlm"), "Qwen3-VL-8B": ("qwen3vl_8b", "vlm"), "InternVL3.5-8B": ("internvl35_8b", "vlm")}
DSS = ["VERITE", "MMFB"]
Odir = lambda DS: f"outputs/{DS}/full_usable/main_comparison"
Sdir = lambda DS: f"data/{DS}/processed/full_usable/splits_gemini"


def bases(DS, t, kd, prompt):
    O = Odir(DS)
    if prompt == "unified":
        OU = f"{O}/unified"
        ns = f"{OU}/{t}_slm_only_confidence_{{sp}}_uni" if kd == "txt" else f"{OU}/{t}_vlm_only_confidence_{{sp}}_uni"
        nr = f"{OU}/{t}_always_rag_confidence_{{sp}}_gemini{{v}}_uni" if kd == "txt" else f"{OU}/{t}_rag_confidence_{{sp}}_gemini{{v}}_uni"
    else:
        ns = f"{O}/slm_only/{t}_slm_only_confidence_{{sp}}_v2" if kd == "txt" else f"{O}/vlm_only/{t}_vlm_only_confidence_{{sp}}_v2"
        nr = f"{O}/always_rag/{t}_always_rag_confidence_{{sp}}_gemini{{v}}_v2" if kd == "txt" else f"{O}/vlm_rag/{t}_rag_confidence_{{sp}}_gemini{{v}}_v2"
    return ns, nr


def sid(r): return str(r.get("sample_id", r.get("id")))


def load(p):
    p = Path(p)
    return {sid(r): r for r in map(json.loads, (l for l in open(p, encoding="utf-8") if l.strip()))} if p.exists() else None


def group_of(image_path, fallback):
    m = re.search(r"_(\d+)$", Path(str(image_path or "")).stem)
    return m.group(1) if m else fallback


def stats(g, p):
    return np.concatenate([np.stack([(g == c) & (p == c), g == c, p == c], 1) for c in range(3)], 1).astype(float)


def f1_from(Sx, cls=None):
    f = []
    for c in range(3):
        tp, gc, pc = Sx[..., 3 * c], Sx[..., 3 * c + 1], Sx[..., 3 * c + 2]
        d = gc + pc; f.append(np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0))
    return f[cls] if cls is not None else sum(f) / 3


def boot(g, a, b, groups):
    ug, gi = np.unique(groups, return_inverse=True); G = len(ug)
    Sa = np.zeros((G, 9)); Sb = np.zeros((G, 9)); np.add.at(Sa, gi, stats(g, a)); np.add.at(Sb, gi, stats(g, b))
    W = np.random.RandomState(1).multinomial(G, np.full(G, 1 / G), size=B).astype(float)
    d = f1_from(W @ Sa) - f1_from(W @ Sb); e = float(f1_from(Sa.sum(0)) - f1_from(Sb.sum(0)))
    return e, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj


f3 = lambda x: f"{x:.3f}"
fd = lambda t: f"{t[0]:+.3f}{'*' if t[3] < .05 else ''} [{t[1]:+.3f},{t[2]:+.3f}]"
mf = lambda g, p: float(f1_from(stats(g, p).sum(0)))
oo = lambda g, p: float(f1_from(stats(g, p).sum(0), 2))

R, missing, parse = {}, [], []
for DS in DSS:
    feat = load(f"{Sdir(DS)}/verite_stage1_features_test.jsonl")
    ev = load(f"{Sdir(DS)}/retrieved_evidence_brave_q4_k10_test.jsonl")
    for M, (t, kd) in TAGS.items():
        for prompt in ["unified", "original"]:
            ns, nr = bases(DS, t, kd, prompt)
            P = {}
            for cal, suf in [("raw", "_reparsed"), ("calp", "_calp_reparsed")]:
                P[("slm", cal)] = load(f"{ns.format(sp='test')}{suf}.jsonl")
                for v in ["", "_nofc"]:
                    P[("rag" + v, cal)] = load(f"{nr.format(sp='test', v=v)}{suf}.jsonl")
            if any(x is None for x in P.values()):
                missing.append(f"{prompt} {DS} {M}: " + ", ".join(f"{k[0]}/{k[1]}" for k, x in P.items() if x is None)); continue
            if prompt == "unified":
                for sp in ["dev", "test"]:
                    for nm, b in [("No-RAG", ns.format(sp=sp)), ("real", nr.format(sp=sp, v="")), ("nofc", nr.format(sp=sp, v="_nofc"))]:
                        d = load(f"{b}_reparsed.jsonl")
                        parse.append(dict(dataset=DS, verifier=M, split=sp, cond=nm, n=len(d), parse_fail=sum(r.get("pred_label") not in LID for r in d.values())))
            ids = sorted(k for k in P[("slm", "raw")] if feat.get(k, {}).get("label") in LID and all(k in x for x in P.values()))
            g = np.array([LID[feat[k]["label"]] for k in ids])
            grp = np.array([group_of(feat[k].get("image_path"), k) for k in ids]) if DS == "VERITE" else np.array(ids)
            has_ev = np.array([len((ev.get(k) or {}).get("evidence") or []) > 0 for k in ids])
            A = {}
            for (c, cal), x in P.items():
                a = np.array([LID.get(x[k].get("pred_label"), 3) for k in ids])
                A[(c, cal)] = a
            for cal in ["raw", "calp"]:
                for v in ["rag", "rag_nofc"]:
                    A[(v, cal)] = np.where(A[(v, cal)] == 3, A[("slm", cal)], A[(v, cal)])
            R[(prompt, DS, M)] = dict(g=g, grp=grp, has_ev=has_ev, A=A, n=len(ids))

for m in missing:
    print("[missing]", m)
rows = []
for DS in DSS:
    for M in TAGS:
        if ("unified", DS, M) not in R:
            continue
        x = R[("unified", DS, M)]; g, grp, A = x["g"], x["grp"], x["A"]
        row = dict(dataset=DS, verifier=M, n=x["n"])
        row["noRAG_calp"] = mf(g, A[("slm", "calp")]); row["RAG_nofc_calp"] = mf(g, A[("rag_nofc", "calp")])
        for key, (v, cal) in {"calp_nofc": ("rag_nofc", "calp"), "calp_real": ("rag", "calp"), "raw_nofc": ("rag_nofc", "raw"), "raw_real": ("rag", "raw")}.items():
            row[key] = boot(g, A[(v, cal)], A[("slm", cal)], grp)
        for cal in ["raw", "calp"]:
            row[f"ooc_{cal}"] = (oo(g, A[("slm", cal)]), oo(g, A[("rag", cal)]))
        if ("original", DS, M) in R:
            y = R[("original", DS, M)]
            row["noRAG_orig"] = (mf(y["g"], y["A"][("slm", "raw")]), mf(y["g"], y["A"][("slm", "calp")]))
            row["orig_calp_nofc"] = boot(y["g"], y["A"][("rag_nofc", "calp")], y["A"][("slm", "calp")], y["grp"])
        row["noRAG_uni"] = (mf(g, A[("slm", "raw")]), mf(g, A[("slm", "calp")]))
        row["dist"] = {c: np.bincount(A[(c, "raw")], minlength=4)[:3] / len(g) for c in ["slm", "rag"]}
        if DS == "MMFB":
            h = x["has_ev"]; row["ev731"] = (int(h.sum()), boot(g[h], A[("rag", "calp")][h], A[("slm", "calp")][h], grp[h]))
        rows.append(row)

full = len(rows) == 12
hp = holm([r["calp_nofc"][3] for r in rows]) if rows else []
ho = holm([r["orig_calp_nofc"][3] for r in rows if "orig_calp_nofc" in r]) if all("orig_calp_nofc" in r for r in rows) else None
for r, h in zip(rows, hp):
    r["holm"] = h
if ho is not None:
    for r, h in zip(rows, ho):
        r["holm_orig"] = h
print(f"Settings: {len(rows)}/12" + ("" if full else "  ← All 12 settings are required for the paper's Holm correction"))

T1 = pd.DataFrame([dict(dataset=r["dataset"], verifier=r["verifier"], n=r["n"], **{"No-RAG": f3(r["noRAG_calp"]), "RAG": f3(r["RAG_nofc_calp"]),
                   "Δ": f"{r['calp_nofc'][0]:+.3f}", "95% CI": f"[{r['calp_nofc'][1]:+.3f}, {r['calp_nofc'][2]:+.3f}]", "Holm p": f"{r['holm']:.3f}"}) for r in rows])
print("\n===== [1] Main results: calp + nofc, Always-RAG − No-RAG macro-F1"); print(T1.to_string(index=False))
T2 = pd.DataFrame([dict(dataset=r["dataset"], verifier=r["verifier"], **{"calp+real": fd(r["calp_real"]), "uncalibrated nofc": fd(r["raw_nofc"]),
                   "uncalibrated real": fd(r["raw_real"])}) for r in rows])
print("\n===== [2][3] Additional: calp + real, uncalibrated nofc, uncalibrated real (Δ [95% CI], * = CI excludes zero)"); print(T2.to_string(index=False))
T4 = pd.DataFrame([dict(dataset=r["dataset"], verifier=r["verifier"],
                        **{"OOC F1 uncalibrated": f"{r['ooc_raw'][0]:.3f} → {r['ooc_raw'][1]:.3f} ({r['ooc_raw'][1] - r['ooc_raw'][0]:+.3f})",
                           "OOC F1 calibrated": f"{r['ooc_calp'][0]:.3f} → {r['ooc_calp'][1]:.3f} ({r['ooc_calp'][1] - r['ooc_calp'][0]:+.3f})"}) for r in rows])
print("\n===== [4] OOC F1: No-RAG → RAG(real)"); print(T4.to_string(index=False))
T5 = pd.DataFrame([dict(dataset=r["dataset"], verifier=r["verifier"],
                        **{"uncalibrated unified/original": f"{r['noRAG_uni'][0]:.3f} / {r['noRAG_orig'][0]:.3f}" if "noRAG_orig" in r else f3(r["noRAG_uni"][0]),
                           "calibrated unified/original": f"{r['noRAG_uni'][1]:.3f} / {r['noRAG_orig'][1]:.3f}" if "noRAG_orig" in r else f3(r["noRAG_uni"][1])}) for r in rows])
print("\n===== [5] No-RAG macro-F1: unified / original prompt"); print(T5.to_string(index=False))
T6 = pd.DataFrame([dict(dataset=r["dataset"], verifier=r["verifier"],
                        **{"No-RAG T/M/O": "/".join(f"{v:.2f}" for v in r["dist"]["slm"]), "RAG real T/M/O": "/".join(f"{v:.2f}" for v in r["dist"]["rag"])}) for r in rows])
print("\n===== [6] Uncalibrated prediction label distribution (True/Miscaptioned/OOC proportions; invalid RAG predictions fall back to No-RAG)"); print(T6.to_string(index=False))

pos = [r for r in rows if r["holm"] < .05 and r["calp_nofc"][0] > 0]; neg = [r for r in rows if r["holm"] < .05 and r["calp_nofc"][0] < 0]
print("\n===== [7] Summary (calp + nofc, unified prompts)")
print(f"Holm-significant improvements: {len(pos)} {[r['dataset'] + ' ' + r['verifier'] for r in pos]}")
print(f"Holm-significant declines: {len(neg)} {[r['dataset'] + ' ' + r['verifier'] for r in neg]}")
print(f"Significant positive before Holm: {sum(r['calp_nofc'][3] < .05 and r['calp_nofc'][0] > 0 for r in rows)}, significant negative: {sum(r['calp_nofc'][3] < .05 and r['calp_nofc'][0] < 0 for r in rows)}")
if rows:
    mx = max(rows, key=lambda r: r["calp_nofc"][2]); print(f"Largest CI upper bound: {mx['calp_nofc'][2]:+.3f} ({mx['dataset']} {mx['verifier']})")
print(f"OOC F1(No-RAG → RAG real)decreases: uncalibrated {sum(r['ooc_raw'][1] < r['ooc_raw'][0] for r in rows)}/{len(rows)}, calibrated {sum(r['ooc_calp'][1] < r['ooc_calp'][0] for r in rows)}/{len(rows)}")

print("\n===== Differences from original prompt comparisons (sign or significance)")
ch = []
for r in rows:
    if "orig_calp_nofc" not in r:
        continue
    o, u = r["orig_calp_nofc"], r["calp_nofc"]
    sig = lambda t, p: ("significant" if p < .05 else "n.s.")
    diff = []
    if np.sign(o[0]) != np.sign(u[0]): diff.append("sign")
    if (o[3] < .05) != (u[3] < .05): diff.append("significance before Holm")
    if "holm_orig" in r and (r["holm_orig"] < .05) != (r["holm"] < .05): diff.append("significance after Holm")
    ch.append(dict(dataset=r["dataset"], verifier=r["verifier"], original=f"{fd(o)} Holm p={r.get('holm_orig', float('nan')):.3f}",
                   unified=f"{fd(u)} Holm p={r['holm']:.3f}", changed=", ".join(diff) or "-"))
C = pd.DataFrame(ch); print(C.to_string(index=False) if len(C) else "(not comparable)")

print("\n===== MMFB samples with available evidence only: calp + real, Always-RAG − No-RAG (unified prompts)")
for r in rows:
    if "ev731" in r:
        print(f"{r['verifier']:15s} n={r['ev731'][0]}  {fd(r['ev731'][1])}")

print("\n===== Parse failures (unified prompts, generated output _reparsed version)")
PD = pd.DataFrame(parse)
if len(PD):
    print(PD.pivot_table(index=["dataset", "verifier"], columns=["split", "cond"], values="parse_fail", aggfunc="sum").to_string())

pd.DataFrame([{k: (str(v) if isinstance(v, (tuple, dict)) else v) for k, v in r.items()} for r in rows]).to_csv(OUT / "G_main.csv", index=False)
if full:
    print(f"\n[Recorded experiment G criterion] Holm-significant improvements {len(pos)}/12 → {'HG supported' if not pos else 'HG not supported'}")
else:
    print(f"\n[Recorded experiment G criterion] Pending: only {len(rows)}/12 available")
