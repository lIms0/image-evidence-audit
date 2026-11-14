"""Score candidate labels using teacher-forced log-probabilities."""
import argparse, json, math, re, sys
from pathlib import Path

import torch
from tqdm import tqdm


LABELS = ["true", "miscaptioned", "out-of-context"]
PREFIX_RE = re.compile(r'"label"\s*:\s*"')
DEFAULT_PREFIX = '{"label": "'


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sid_of(r):
    return str(r.get("sample_id", r.get("id")))


def prefix_of(raw):
    raw = str(raw or "")
    m = PREFIX_RE.search(raw)
    return (raw[: m.end()], True) if m else (DEFAULT_PREFIX, False)


@torch.no_grad()
def cand_logprob(model, base_ids, cand_ids, extra):
    n, L = cand_ids.shape[1], base_ids.shape[1]
    ids = torch.cat([base_ids, cand_ids.to(base_ids.device)], dim=1)
    ex = {}
    for k, v in extra.items():
        if k != "pixel_values" and torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == 1 and v.shape[1] == L:
            ex[k] = torch.cat([v, torch.zeros((1, n) + tuple(v.shape[2:]), dtype=v.dtype, device=v.device)], dim=1)
        else:
            ex[k] = v
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **ex).logits
    lp = torch.log_softmax(logits[0, L - 1: L + n - 1].float(), dim=-1)
    return lp.gather(1, cand_ids[0].to(lp.device).unsqueeze(1)).sum().item()


def summarize(lps):
    m = max(lps); e = [math.exp(x - m) for x in lps]; z = sum(e); p = [x / z for x in e]
    h = -sum(x * math.log(x) for x in p if x > 0)
    i = max(range(3), key=lambda k: p[k])
    return dict(p_true=p[0], p_mis=p[1], p_ooc=p[2], conf_maxp=p[i], conf_negent=1 - h / math.log(3),
                logit_pred=LABELS[i], label_logprobs=lps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["llama", "qwenvl", "generic"], required=True)
    ap.add_argument("--model_tag", default="llama32_3b", help="llama backend: llama32_3b, llama31_8b ...")
    ap.add_argument("--model_id", default=None, help="generic backend: Hugging Face model ID")
    ap.add_argument("--mode", choices=["slm", "rag"], default="slm")
    ap.add_argument("--evidence_path", default=None)
    ap.add_argument("--feature_path", required=True)
    ap.add_argument("--pred_path", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hide_url_query", action="store_true")
    ap.add_argument("--max_evidence", type=int, default=5)
    ap.add_argument("--evidence_order", choices=["cache", "relevance"], default="cache")
    ap.add_argument("--exclude_factcheck_domains", action="store_true",
                    help="Match the fact-checking filter used during RAG inference")
    a = ap.parse_args()
    rag = a.mode == "rag"
    assert not rag or a.evidence_path, "--mode rag requires --evidence_path"

    from image_evidence_audit.inference.infer_text_rag import select_evidence, load_jsonl_by_id
    ev = load_jsonl_by_id(a.evidence_path) if rag else {}
    sel_of = (
        lambda f: select_evidence(
            ev.get(sid_of(f), {}), max_evidence=a.max_evidence,
            evidence_order=a.evidence_order,
            exclude_factcheck=a.exclude_factcheck_domains,
        )
    ) if rag else (lambda f: [])
    feats = {sid_of(r): r for r in load_jsonl(a.feature_path)}
    preds = load_jsonl(a.pred_path)[: a.limit]

    if a.backend == "llama":
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from image_evidence_audit.inference.infer_text_no_rag import build_prompt as slm_prompt, get_model_path
        from image_evidence_audit.inference.infer_text_rag import build_prompt as rag_prompt
        mp = get_model_path(a.model_tag)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(mp, torch_dtype=torch.float16, device_map="auto", local_files_only=True).eval()
        prompt_of = (lambda f: rag_prompt(f, sel_of(f), hide_url_query=a.hide_url_query)) if rag else slm_prompt

        def base_inputs(f, prefix):
            text = tok.apply_chat_template([{"role": "user", "content": prompt_of(f)}], tokenize=False,
                                           add_generation_prompt=True) + prefix
            return tok(text, return_tensors="pt").input_ids.to(model.device), {}
    elif a.backend == "qwenvl":
        from qwen_vl_utils import process_vision_info
        from image_evidence_audit.inference.infer_qwen25vl import build_vlm_prompt, load_processor_model, vlm_messages
        from image_evidence_audit.inference.qwen25vl_helpers import resolve_image_path
        processor, model = load_processor_model()
        tok = processor.tokenizer

        def base_inputs(f, prefix):
            msgs = vlm_messages(resolve_image_path(f), build_vlm_prompt(f, sel_of(f), rag, a.hide_url_query))
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
            imgs, vids = process_vision_info(msgs)
            x = processor(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to(model.device)
            return x["input_ids"], {"pixel_values": x["pixel_values"], "image_grid_thw": x["image_grid_thw"]}
    else:
        from image_evidence_audit.inference.infer_vlm_generic import load_generic, build_inputs
        from image_evidence_audit.inference.infer_qwen25vl import build_vlm_prompt
        proc, model = load_generic(a.model_id)
        tok = proc.tokenizer

        def base_inputs(f, prefix):
            x = build_inputs(proc, model, f, build_vlm_prompt(f, sel_of(f), rag, a.hide_url_query), prefix)
            return x["input_ids"], {k: v for k, v in x.items() if k not in ("input_ids", "attention_mask")}

    cand = [tok(c, add_special_tokens=False, return_tensors="pt").input_ids for c in LABELS]
    n_ok = n_prefix = n_agree = 0
    Path(a.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_path, "w", encoding="utf-8") as fo:
        for r in tqdm(preds, desc=f"label-logit {a.backend}/{a.mode}"):
            f = feats.get(sid_of(r))
            if f is None:
                fo.write(json.dumps(dict(r, logit_error="no_feature"), ensure_ascii=False) + "\n"); continue
            try:
                prefix, found = prefix_of(r.get("raw_output"))
                ids, extra = base_inputs(f, prefix)
                s = summarize([cand_logprob(model, ids, c, extra) for c in cand])
                s["logit_prefix_from_output"] = found
                n_ok += 1; n_prefix += found; n_agree += s["logit_pred"] == r.get("pred_label")
                fo.write(json.dumps(dict(r, **s), ensure_ascii=False) + "\n")
            except Exception as e:
                fo.write(json.dumps(dict(r, logit_error=repr(e)), ensure_ascii=False) + "\n")
    print(json.dumps(dict(out=a.out_path, mode=a.mode, rows=len(preds), scored=n_ok, prefix_from_output=n_prefix,
                          logit_pred_eq_greedy=round(n_agree / max(n_ok, 1), 3))))


if __name__ == "__main__":
    main()
