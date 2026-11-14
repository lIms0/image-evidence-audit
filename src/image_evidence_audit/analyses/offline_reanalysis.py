"""Audit retrieval acceptance rules, routing, priors, and leakage from cached predictions."""
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from scipy.stats import spearmanr

LABELS = ["true", "miscaptioned", "out-of-context"]
FC_DOMAINS = [
    "snopes.com", "politifact.com", "factcheck.org", "fullfact.org", "factcheck.afp.com",
    "leadstories.com", "checkyourfact.com", "boomlive.in", "altnews.in", "misbar.com",
    "poynter.org", "truthorfiction.com", "factly.in", "newschecker.in", "vishvasnews.com",
    "logicallyfacts.com", "africacheck.org", "healthfeedback.org", "sciencefeedback.co",
    "climatefeedback.org", "verafiles.org", "teyit.org", "maldita.es", "newtral.es",
    "correctiv.org", "dpa-factchecking.com", "aap.com.au/factcheck", "usatoday.com/story/news/factcheck",
    "reuters.com/fact-check", "reuters.com/article/fact-check", "reuters.com/article/factcheck",
    "apnews.com/article/fact-check", "apnews.com/hub/ap-fact-check", "factcheck.thequint.com",
    "thequint.com/news/webqoof", "indiatoday.in/fact-check", "washingtonpost.com/politics/fact-checker",
    "bbc.com/news/reality_check", "fact-check", "factcheck",
]


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sid_of(r):
    return str(r.get("sample_id", r.get("id", r.get("pair_id"))))


def norm(x):
    if x is None:
        return None
    x = str(x).strip().lower().replace("_", "-")
    return {"mis-captioned": "miscaptioned", "out of context": "out-of-context", "ooc": "out-of-context"}.get(x, x)


def fnum(x, d=0.0):
    try:
        return d if x is None else float(x)
    except Exception:
        return d


def is_fc(url):
    u = (url or "").lower()
    netloc = urlparse(u).netloc.replace("www.", "")
    full = netloc + urlparse(u).path
    return any(d in full for d in FC_DOMAINS)


def group_of(sid, feat):
    if str(sid).startswith("mmfb_") or feat.get("dataset") == "MMFakeBench":
        return str(sid)
    stem = Path(str(feat.get("image_path") or "")).stem
    m = re.search(r"_(\d+)$", stem)
    return m.group(1) if m else (stem or str(sid))


def build_frame(slm_p, rag_p, feat_p, ev_p, max_ev=5):
    slm = {sid_of(r): r for r in load_jsonl(slm_p)}
    rag = {sid_of(r): r for r in load_jsonl(rag_p)}
    feat = {sid_of(r): r for r in load_jsonl(feat_p)} if feat_p else {}
    ev = {sid_of(r): r for r in load_jsonl(ev_p)} if ev_p else {}
    rows, dropped = [], Counter()
    for sid in sorted(slm, key=lambda x: (len(x), x)):
        s, r, f, e = slm[sid], rag.get(sid, {}), feat.get(sid, {}), ev.get(sid, {})
        gold = norm(s.get("gold_label", s.get("label", f.get("label"))))
        sp, rp = norm(s.get("pred_label")), norm(r.get("pred_label"))
        if gold not in LABELS:
            dropped["gold"] += 1; continue
        if sp not in LABELS:
            dropped["slm_invalid"] += 1; continue
        rag_valid = rp in LABELS
        if not rag_valid:
            dropped["rag_invalid_kept"] += 1
            rp = "invalid"
        cues = f.get("parsed_visual_cues") or {}
        vt = str(cues.get("visible_text", "") if isinstance(cues, dict) else "").strip().lower()
        evid = e.get("evidence") or []
        if isinstance(r.get("used_evidence_urls"), list):
            used_urls, used_src = [u for u in r["used_evidence_urls"] if u], "rag_output"
        else:
            used_urls, used_src = [x.get("url") for x in evid[:max_ev]], "cache_prefix"
        claim = f.get("claim") or s.get("claim") or ""
        rows.append(dict(
            sid=sid, gold=gold, slm=sp, rag=rp, rag_valid=rag_valid,
            group=group_of(sid, f), used_urls=used_urls, used_src=used_src,
            c_s=fnum(s.get("confidence")), c_r=fnum(r.get("confidence")),
            support=str(r.get("evidence_support") or "").strip().lower(),
            calls=int(fnum(r.get("retrieval_calls_used"), 0)),
            tok_s=fnum(s.get("total_tokens")), tok_r=fnum(r.get("total_tokens")),
            clip_sim=fnum(f.get("clip_similarity_raw"), np.nan),
            claim=claim, pair_id=f.get("pair_id"),
            cap_len=len(claim.split()),
            n_caps=len(re.findall(r"\b[A-Z][a-z]+", claim)),
            has_ocr=int(vt not in ("", "unknown", "none", "n/a")),
            n_ev=len(evid), n_q=len(e.get("queries") or []),
            fc_any=int(any(is_fc(x.get("url")) for x in evid)),
            fc_top5=int(any(is_fc(u) for u in used_urls)),
            fc_top5_n=sum(is_fc(u) for u in used_urls),
            top5_n=len(used_urls),
        ))
    df = pd.DataFrame(rows)
    return df, dict(dropped), ev


def metrics(gold, pred):
    return dict(
        acc=accuracy_score(gold, pred),
        macro_f1=f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
        **{f"f1_{k}": v for k, v in zip(["T", "M", "OOC"], f1_score(gold, pred, labels=LABELS, average=None, zero_division=0))},
    )


def apply_policy(df, trig, mode):
    """Apply a common retrieval trigger and the selected label acceptance rule."""
    trig = np.asarray(trig, bool)
    differ = (df.slm.values != df.rag.values) & df.rag_valid.values
    if mode == "gate":
        accept = trig & differ & (df.support.values == "supports")
    else:
        accept = trig & differ
    pred = np.where(accept, df.rag.values, df.slm.values)
    return pred, accept


def evaluate(df, trig, mode, always_overwrite=False):
    pred, accept = apply_policy(df, trig, mode)
    trig = np.asarray(trig, bool)
    if always_overwrite:
        pred = df.rag.values
    m = metrics(df.gold.values, pred)
    tok = df.tok_r.values if always_overwrite else df.tok_s.values + np.where(trig, df.tok_r.values, 0)
    m.update(trigger_rate=trig.mean(), n_trigger=int(trig.sum()), accept_rate=accept.mean(),
             calls=np.where(trig, df.calls.values, 0).mean(), tokens=tok.mean(),
             rag_failed=int((trig & ~df.rag_valid.values).sum()))
    return m, pred


def conf_trigger(df, t):
    return df.c_s.values < t


def select_t(df, lam, ts):
    best = None
    for t in ts:
        m, _ = evaluate(df, conf_trigger(df, t), "gate")
        key = (m["macro_f1"] - lam * m["trigger_rate"], m["macro_f1"], -m["trigger_rate"])
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


T_GRID = [round(x / 20, 2) for x in range(0, 21)]


# ---------------------------------------------------------------- A1
def run_a1(dev, test, t_perf, seeds, out):
    rows = []
    n = len(test)
    conf = conf_trigger(test, t_perf)
    rate = conf.mean()
    oracle = test.slm.values != test.gold.values
    for mode in ["overwrite", "gate"]:
        m, _ = evaluate(test, np.ones(n, bool), mode, always_overwrite=(mode == "overwrite"))
        rows.append(dict(trigger="always", accept=mode, **m))
        ms = []
        for sd in range(seeds):
            rng = np.random.RandomState(sd)
            ms.append(evaluate(test, rng.rand(n) < rate, mode)[0])
        md = pd.DataFrame(ms)
        r = dict(trigger=f"random(rate={rate:.4f},{seeds}seeds)", accept=mode)
        for k in md.columns:
            r[k] = md[k].mean(); r[k + "_std"] = md[k].std(ddof=1)
        rows.append(r)
        m, _ = evaluate(test, conf, mode)
        rows.append(dict(trigger=f"confidence(t_run={t_perf})", accept=mode, **m))
        m, _ = evaluate(test, oracle, mode)
        rows.append(dict(trigger="oracle(SLM-wrong; upper ref)", accept=mode, **m))
    m, _ = evaluate(test, np.zeros(n, bool), "gate")
    rows.insert(0, dict(trigger="none(SLM-only)", accept="-", **m))
    d = pd.DataFrame(rows)
    d.to_csv(out / "A1_factorial.csv", index=False)
    return d


# ---------------------------------------------------------------- A2
def rank_curve(df, score, mode="gate", name=""):
    order = np.argsort(score, kind="stable")
    n = len(df); res = []
    for k in range(0, n + 1, max(1, n // 100)):
        trig = np.zeros(n, bool); trig[order[:k]] = True
        m, _ = evaluate(df, trig, mode)
        res.append(dict(router=name, **m))
    return res


def run_a2(dev, test, seeds, out):
    res = []
    for t in sorted(set(test.c_s.tolist()) | {1.01}):
        m, _ = evaluate(test, conf_trigger(test, t), "gate")
        res.append(dict(router="confidence", t_run=t, **m))
    n = len(test)
    for rate in np.round(np.arange(0, 1.0001, 0.05), 2):
        ms = [evaluate(test, np.random.RandomState(sd).rand(n) < rate, "gate")[0] for sd in range(seeds)]
        md = pd.DataFrame(ms)
        r = dict(router="random", target_rate=rate)
        for k in md.columns:
            r[k] = md[k].mean(); r[k + "_min"] = md[k].min(); r[k + "_max"] = md[k].max()
        res.append(r)
    if test.clip_sim.notna().all():
        res += rank_curve(test, test.clip_sim.values, name="clip_low_first")
    nonooc = test.slm.values != "out-of-context"
    res.append(dict(router="pred_label(non-OOC)", **evaluate(test, nonooc, "gate")[0]))
    res += rank_curve(test, test.c_s.values + np.where(nonooc, 0, 10), name="pred_label_then_conf")
    cols = ["c_s", "clip_sim", "cap_len", "n_caps", "has_ocr"]
    Xd, Xt = dev[cols].fillna(dev[cols].median()).values, test[cols].fillna(dev[cols].median()).values
    yd = (dev.slm != dev.gold).astype(int).values
    lr = LogisticRegression(max_iter=1000)
    cv = cross_val_predict(lr, Xd, yd, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    cv_auc = roc_auc_score(yd, cv) if len(set(yd)) > 1 else np.nan
    lr.fit(Xd, yd)
    res += rank_curve(test, -lr.predict_proba(Xt)[:, 1], name="learned_lr")
    res += rank_curve(test, np.where(test.slm.values != test.gold.values, 0, 1) + test.c_s.values * 1e-3, name="oracle")
    d = pd.DataFrame(res)
    d.to_csv(out / "A2_routing_curves.csv", index=False)
    (out / "A2_learned_router_dev_cv_auroc.txt").write_text(f"{cv_auc:.4f}\n")
    try:
        plot_a2(d, out)
    except Exception as e:
        print("[A2] plot skipped:", e)
    return d, cv_auc


def plot_a2(d, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True)
    style = {"confidence": ("#0072B2", "o"), "clip_low_first": ("#E69F00", "s"), "pred_label_then_conf": ("#009E73", "^"),
             "learned_lr": ("#CC79A7", "D"), "oracle": ("#000000", "")}
    for ax, y in zip(axes, ["macro_f1", "f1_OOC"]):
        r = d[d.router == "random"].sort_values("trigger_rate")
        ax.fill_between(r.trigger_rate, r[y + "_min"], r[y + "_max"], color="0.85", label="random (min–max)")
        ax.plot(r.trigger_rate, r[y], color="0.5", lw=1)
        for name, (c, mk) in style.items():
            s = d[d.router == name].sort_values("trigger_rate")
            if len(s):
                ax.plot(s.trigger_rate, s[y], color=c, marker=mk, ms=2.5, lw=1, label=name,
                        ls="--" if name == "oracle" else "-", markevery=max(1, len(s) // 10))
        ax.set_ylabel({"macro_f1": "Macro-F1", "f1_OOC": "OOC F1"}[y]); ax.grid(alpha=.3)
    axes[1].set_xlabel("Trigger rate"); axes[0].legend(fontsize=5, ncol=2)
    fig.tight_layout(); fig.savefig(out / "A2_routing_curves.pdf"); fig.savefig(out / "A2_routing_curves.png", dpi=200)


# ---------------------------------------------------------------- A3
def run_a3(dev, test, out):
    rep = {}
    for name, df in [("dev", dev), ("test", test)]:
        correct = (df.slm == df.gold).astype(int)
        vc = df.c_s.value_counts().sort_index()
        acc_by = df.assign(correct=correct).groupby("c_s").correct.agg(["mean", "size"])
        fix_by = df.assign(fixed=((df.slm != df.gold) & (df.rag == df.gold)).astype(int),
                           broke=((df.slm == df.gold) & (df.rag != df.gold)).astype(int)).groupby("c_s")[["fixed", "broke"]].mean()
        tab = pd.concat([vc.rename("count"), acc_by["mean"].rename("slm_acc"), fix_by], axis=1)
        tab.to_csv(out / f"A3_confidence_table_{name}.csv")
        rep[name] = dict(
            n_unique=int(df.c_s.nunique()), values=vc.to_dict(),
            auroc_correct=float(roc_auc_score(correct, df.c_s)) if correct.nunique() > 1 else None,
            spearman_cs_clip=float(spearmanr(df.c_s, df.clip_sim, nan_policy="omit").correlation) if df.clip_sim.notna().any() else None,
            pred_dist_by_cs={str(k): v for k, v in df.groupby("c_s").slm.value_counts().unstack(fill_value=0).to_dict("index").items()},
        )
    (out / "A3_confidence_diag.json").write_text(json.dumps(rep, indent=2, default=str))
    return rep


# ---------------------------------------------------------------- A4
def group_sample(df, rng):
    groups = df.groupby("group").indices
    keys = list(groups); idx = []
    while len(idx) < len(df):
        idx.extend(groups[keys[rng.randint(len(keys))]])
    return df.iloc[idx[:len(df)]].reset_index(drop=True)


def group_split(full, n_dev, rng):
    groups = full.groupby("group").indices
    keys = list(groups); rng.shuffle(keys)
    dev_idx = []
    for k in keys:
        if len(dev_idx) >= n_dev: break
        dev_idx.extend(groups[k])
    mask = np.zeros(len(full), bool); mask[dev_idx] = True
    return full[mask], full[~mask]


def run_a4(dev, test, n_boot, lams, out):
    rows = []
    rng = np.random.RandomState(0)
    for b in range(n_boot):
        bd = group_sample(dev, rng)
        r = dict(boot=b)
        for tag, lam in [("perf", 0.0), ("bal", 0.05)]:
            t = select_t(bd, lam, T_GRID)
            m, _ = evaluate(test, conf_trigger(test, t), "gate")
            r.update({f"{tag}_t": t, f"{tag}_macro_f1": m["macro_f1"], f"{tag}_rate": m["trigger_rate"]})
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(out / "A4_bootstrap.csv", index=False)
    summ = {}
    for tag in ["perf", "bal"]:
        x = d[f"{tag}_macro_f1"]
        summ[tag] = dict(t_dist=d[f"{tag}_t"].value_counts().sort_index().to_dict(), mean=x.mean(), std=x.std(),
                         p5=x.quantile(.05), p95=x.quantile(.95))
    lam_rows = []
    for lam in lams:
        t = select_t(dev, lam, T_GRID)
        m, _ = evaluate(test, conf_trigger(test, t), "gate")
        lam_rows.append(dict(lam=lam, t_run=t, **m))
    pd.DataFrame(lam_rows).to_csv(out / "A4_lambda_sensitivity.csv", index=False)
    full = pd.concat([dev, test]).reset_index(drop=True)
    rs = []
    for i in range(100):
        nd, nt = group_split(full, len(dev), np.random.RandomState(1000 + i))
        t = select_t(nd, 0.0, T_GRID)
        m, _ = evaluate(nt, conf_trigger(nt, t), "gate")
        ms, _ = evaluate(nt, np.zeros(len(nt), bool), "gate")
        ma, _ = evaluate(nt, np.ones(len(nt), bool), "overwrite", always_overwrite=True)
        rs.append(dict(split=i, t=t, sel=m["macro_f1"], slm=ms["macro_f1"], always=ma["macro_f1"]))
    pd.DataFrame(rs).to_csv(out / "A4_resplit.csv", index=False)
    summ["resplit"] = pd.DataFrame(rs)[["sel", "slm", "always"]].agg(["mean", "std"]).to_dict()
    (out / "A4_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    return summ


# ---------------------------------------------------------------- A5
def run_a5(test, out):
    t = test.assign(s_ok=test.slm == test.gold, r_ok=test.rag == test.gold)
    t["cell"] = np.select([t.s_ok & t.r_ok, t.s_ok & ~t.r_ok, ~t.s_ok & t.r_ok], ["both", "slm_only", "rag_only"], "neither")
    tab = pd.crosstab(t.gold, t.cell)
    tab.to_csv(out / "A5_transition_by_class.csv")
    ooc = t[t.gold == "out-of-context"]; mis = t[t.gold == "miscaptioned"]
    rep = dict(
        ooc_rag_true_and_supports=float(((ooc.rag == "true") & (ooc.support == "supports")).mean()),
        ooc_rag_pred_dist=ooc.rag.value_counts(normalize=True).to_dict(),
        ooc_support_dist=ooc.support.value_counts(normalize=True).to_dict(),
        mis_rag_fixes_slm_error=float(((mis.slm != mis.gold) & (mis.rag == mis.gold)).sum() / max((mis.slm != mis.gold).sum(), 1)),
        support_dist_by_gold=pd.crosstab(t.gold, t.support, normalize="index").to_dict("index"),
        gate_effect={f"{g}|{sp}": v for (g, sp), v in pd.crosstab([t.gold, t.support], t.cell).to_dict("index").items()},
    )
    bins = pd.cut(t.c_s, [-0.01, .35, .5, .7, 1.01])
    pd.crosstab([bins, t.gold], t.cell).to_csv(out / "A5_transition_by_cs_bin.csv")
    (out / "A5_summary.json").write_text(json.dumps(rep, indent=2, default=str))
    return rep


# ---------------------------------------------------------------- A6
def run_a6(dev, test, ev_test, out):
    qd = Counter(len(e.get("queries") or []) for e in ev_test.values())
    cd = Counter(test.calls)
    rep = dict(query_count_dist_test=dict(qd), calls_field_dist_test=dict(cd),
               evidence_count_desc_test=test.n_ev.describe().to_dict(), top5_count_dist=dict(Counter(test.top5_n)),
               tok_slm_mean=test.tok_s.mean(), tok_rag_mean=test.tok_r.mean())
    (out / "A6_cost_defs.json").write_text(json.dumps(rep, indent=2, default=float))
    return rep


# ---------------------------------------------------------------- A7
def run_a7(dev, test, out):
    import itertools
    if dev.clip_sim.isna().any() or test.clip_sim.isna().any():
        return None
    qs = np.unique(np.quantile(dev.clip_sim, np.linspace(0, 1, 41)))
    best = None
    for a, b in itertools.combinations(qs, 2):
        for perm in itertools.permutations(LABELS):
            p = np.where(dev.clip_sim < a, perm[0], np.where(dev.clip_sim < b, perm[1], perm[2]))
            f = f1_score(dev.gold, p, labels=LABELS, average="macro", zero_division=0)
            if best is None or f > best[0]:
                best = (f, a, b, perm)
    f, a, b, perm = best
    p = np.where(test.clip_sim < a, perm[0], np.where(test.clip_sim < b, perm[1], perm[2]))
    m = dict(dev_macro_f1=f, th=[a, b], order=perm, **metrics(test.gold, p))
    (out / "A7_clip_only.json").write_text(json.dumps(m, indent=2, default=float))
    return m


# ---------------------------------------------------------------- A8
def run_a8(test, ev_test, out):
    dom_all, dom_top5 = Counter(), Counter()
    fc_all = fc_tot = 0
    for e in ev_test.values():
        for x in e.get("evidence") or []:
            d = urlparse((x.get("url") or "").lower()).netloc.replace("www.", "")
            dom_all[d] += 1; fc_tot += 1; fc_all += is_fc(x.get("url"))
    for urls in test.used_urls:
        for u in urls:
            dom_top5[urlparse((u or "").lower()).netloc.replace("www.", "")] += 1
    pd.DataFrame(dom_all.most_common(), columns=["domain", "n"]).to_csv(out / "A8_domains_all.csv", index=False)
    pd.DataFrame(dom_top5.most_common(), columns=["domain", "n"]).to_csv(out / "A8_domains_top5.csv", index=False)
    t = test.assign(r_ok=(test.rag == test.gold).astype(int))
    rep = dict(
        fc_share_all_results=fc_all / max(fc_tot, 1),
        fc_share_top5_snippets=float(t.fc_top5_n.sum() / max(t.top5_n.sum(), 1)),
        samples_with_fc_in_top5=float(t.fc_top5.mean()),
        samples_with_fc_in_top5_by_class=t.groupby("gold").fc_top5.mean().to_dict(),
        rag_acc_with_fc_top5=t[t.fc_top5 == 1].groupby("gold").r_ok.mean().to_dict(),
        rag_acc_without_fc_top5=t[t.fc_top5 == 0].groupby("gold").r_ok.mean().to_dict(),
        n_with=int(t.fc_top5.sum()), n_without=int((1 - t.fc_top5).sum()),
        used_url_source=t.used_src.value_counts().to_dict(),
    )
    (out / "A8_factcheck_leakage.json").write_text(json.dumps(rep, indent=2, default=float))
    return rep


def run_problem_c(feat_paths, out):
    rows = []
    for p in feat_paths:
        rows += load_jsonl(p)
    df = pd.DataFrame([dict(claim=(r.get("claim") or "").strip().lower(), label=norm(r.get("label")),
                            img=r.get("image_path"), pair=r.get("pair_id")) for r in rows])
    true_caps = set(df[df.label == "true"].claim); true_imgs = set(df[df.label == "true"].img)
    rep = dict(
        ooc_caption_equals_some_true_caption=float(df[df.label == "out-of-context"].claim.isin(true_caps).mean()),
        mis_image_equals_some_true_image=float(df[df.label == "miscaptioned"].img.isin(true_imgs).mean()),
        note="Based on identical image_path strings; verify with original VERITE image IDs if naming differs.",
    )
    (out / "C_verite_structure.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def write_filtered_evidence(ev_path, out_path):
    n_rm = n_tot = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for e in load_jsonl(ev_path):
            evid = e.get("evidence") or []
            keep = [x for x in evid if not is_fc(x.get("url"))]
            n_rm += len(evid) - len(keep); n_tot += len(evid)
            e["evidence"] = keep
            e["retrieved_evidence_count"] = e["available_evidence_count"] = len(keep)
            e["factcheck_removed"] = len(evid) - len(keep)
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[B1] {out_path}: removed {n_rm}/{n_tot}")


def main():
    ap = argparse.ArgumentParser()
    for k in ["slm_dev", "slm_test", "rag_dev", "rag_test", "feat_dev", "feat_test", "ev_dev", "ev_test"]:
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out_dir", default="outputs/VERITE/full_usable/wsdm_offline")
    ap.add_argument("--t_perf", type=float, default=None,
                    help="Select on dev if omitted; use --t_perf 0.70 for the earlier VERITE comparison")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--write_b1_cache", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    dev, dd, _ = build_frame(a.slm_dev, a.rag_dev, a.feat_dev, a.ev_dev)
    test, dt, ev_test = build_frame(a.slm_test, a.rag_test, a.feat_test, a.ev_test)
    print(f"dev n={len(dev)} dropped={dd} | test n={len(test)} dropped={dt}")
    t_dev = select_t(dev, 0.0, T_GRID)
    t_src = "given" if a.t_perf is not None else "dev_selected"
    if a.t_perf is None:
        a.t_perf = t_dev
    print(f"t_perf = {a.t_perf} ({t_src}; dev-selected = {t_dev})")
    leak = sorted(set(dev.group) & set(test.group))
    (out / "C_split_group_overlap.json").write_text(json.dumps(
        dict(n_dev_groups=int(dev.group.nunique()), n_test_groups=int(test.group.nunique()),
             n_overlap=len(leak), overlap_examples=leak[:20]), indent=2))
    print(f"dev/test group overlap: {len(leak)}")

    chk = {}
    chk["always_rag(overwrite)"] = evaluate(test, np.ones(len(test), bool), "overwrite", True)[0]
    for mode in ["gate", "overwrite"]:
        chk[f"selective_t{a.t_perf}_{mode}"] = evaluate(test, conf_trigger(test, a.t_perf), mode)[0]
        chk[f"selective_t0.35_{mode}"] = evaluate(test, conf_trigger(test, 0.35), mode)[0]
    chk["t_perf_used"] = a.t_perf; chk["t_perf_source"] = t_src
    chk["n_dev"] = len(dev); chk["n_test"] = len(test); chk["dropped_dev"] = dd; chk["dropped_test"] = dt
    chk["dev_selected_t_perf"] = t_dev
    chk["dev_selected_t_bal"] = select_t(dev, 0.05, T_GRID)
    (out / "00_reproduce_table1.json").write_text(json.dumps(chk, indent=2, default=float))
    print(json.dumps(chk, indent=2, default=float))

    run_a1(dev, test, a.t_perf, a.seeds, out); print("[A1] done")
    run_a2(dev, test, a.seeds, out); print("[A2] done")
    run_a3(dev, test, out); print("[A3] done")
    run_a4(dev, test, a.n_boot, [0.0, 0.01, 0.02, 0.05, 0.1, 0.2], out); print("[A4] done")
    run_a5(test, out); print("[A5] done")
    run_a6(dev, test, ev_test, out); print("[A6] done")
    run_a7(dev, test, out); print("[A7] done")
    run_a8(test, ev_test, out); print("[A8] done")
    run_problem_c([a.feat_dev, a.feat_test], out); print("[C] done")
    if a.write_b1_cache:
        for p in [a.ev_dev, a.ev_test]:
            write_filtered_evidence(p, str(Path(p).with_name(Path(p).stem + "_nofc.jsonl")))
    print("saved to", out)


if __name__ == "__main__":
    main()
