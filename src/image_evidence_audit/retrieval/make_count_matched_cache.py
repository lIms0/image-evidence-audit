"""Create evidence controls with matched retrieval counts."""
import json, sys
import numpy as np
from image_evidence_audit.analyses.offline_reanalysis import is_fc

S = "data/VERITE/processed/full_usable/splits_gemini"
sid = lambda r: str(r.get("sample_id", r.get("id")))
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
feat = {sid(r): r for r in load(f"{S}/verite_stage1_features_test.jsonl")}
real = {sid(e): e for e in load(f"{S}/retrieved_evidence_brave_q4_k10_test.jsonl")}
nofc = {sid(e): e for e in load(f"{S}/retrieved_evidence_brave_q4_k10_test_nofc.jsonl")}
rs = np.random.RandomState(0); out_e, out_f, lost, nfeas = [], [], [], 0
for k in sorted(real, key=lambda x: (len(x), x)):
    top = (real[k].get("evidence") or [])[:5]
    if not any(is_fc(x.get("url")) for x in top):
        continue
    kl = len(top) - min(5, len(nofc.get(k, {}).get("evidence") or []))
    if kl <= 0:
        continue
    non = [i for i, x in enumerate(top) if not is_fc(x.get("url"))]
    feas = len(non) >= kl
    drop = set(rs.choice(non, kl, replace=False).tolist()) if feas else set(non)
    keep = [x for i, x in enumerate(top) if i not in drop]
    e = dict(real[k]); e.update(evidence=keep, retrieved_evidence_count=len(keep), available_evidence_count=len(keep),
                                cntmatch_removed=len(drop), cntmatch_target_lost=kl, cntmatch_feasible=feas)
    out_e.append(e); out_f.append(feat[k]); lost.append(kl); nfeas += feas
with open(f"{S}/retrieved_evidence_brave_q4_k10_test_cntmatch.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in out_e)
with open(f"{S}/verite_stage1_features_test_cntmatch.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_f)
print(f"[cntmatch] changed samples {len(out_e)}items | exactly matched samples {nfeas}items | mean removed {np.mean(lost):.2f}items")
