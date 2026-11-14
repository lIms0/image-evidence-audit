"""Hugging Face VLM inference with optional retrieved evidence."""
import argparse, json, sys, time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText

from image_evidence_audit.inference.parse_confidence import parse_confidence_prediction
from image_evidence_audit.inference.infer_text_rag import select_evidence, is_factcheck_url, load_jsonl_by_id
from image_evidence_audit.inference.infer_qwen25vl import build_vlm_prompt
from image_evidence_audit.inference.qwen25vl_helpers import resolve_image_path

MAX_PIXELS = 1024 * 28 * 28


def load_image(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = (MAX_PIXELS / float(w * h)) ** 0.5
    if s < 1:
        im = im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
    return im


def load_generic(model_id):
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
    return proc, model


def build_inputs(proc, model, row, prompt, prefix=""):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
    x = proc(text=[text], images=[load_image(resolve_image_path(row))], return_tensors="pt")
    return x.to(model.device, dtype=model.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--tag", required=True, help="Output name prefix, e.g. qwen3vl_8b")
    ap.add_argument("--feature_path", required=True)
    ap.add_argument("--evidence_path", default=None)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--max_evidence", type=int, default=5)
    ap.add_argument("--exclude_factcheck_domains", action="store_true",
                    help="Exclude fact-checking sources from the evidence prompt")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hide_url_query", action="store_true")
    a = ap.parse_args()

    use_ev = a.evidence_path is not None
    rows = [json.loads(l) for l in open(a.feature_path, encoding="utf-8") if l.strip()][: a.limit]
    ev_by_id = load_jsonl_by_id(a.evidence_path) if use_ev else {}
    Path(a.out_dir).mkdir(parents=True, exist_ok=True); Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out_dir) / f"{a.run_name}.jsonl"
    print("model:", a.model_id, "| feature:", a.feature_path, "| evidence:", a.evidence_path, "| samples:", len(rows))

    proc, model = load_generic(a.model_id)
    method = f"{a.tag}_rag_confidence" if use_ev else f"{a.tag}_vlm_only_confidence"
    errors = parse_fail = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for row in tqdm(rows, desc=method):
            sid = row.get("sample_id", row.get("id"))
            ev_row = ev_by_id.get(str(sid), {}) if use_ev else {}
            sel = select_evidence(
                ev_row, max_evidence=a.max_evidence,
                exclude_factcheck=a.exclude_factcheck_domains,
            ) if use_ev else []
            urls = [e.get("url") for e in sel]
            base = {"id": sid, "sample_id": row.get("sample_id"), "pair_id": row.get("pair_id"), "method": method,
                    "model_tag": a.tag, "model_path": a.model_id, "gold_label": row.get("label")}
            try:
                x = build_inputs(proc, model, row, build_vlm_prompt(row, sel, use_ev, a.hide_url_query))
                n_in = int(x["input_ids"].shape[-1]); t0 = time.time()
                with torch.no_grad():
                    gen = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False)
                lat = time.time() - t0
                g = gen[0][n_in:]
                out_text = proc.batch_decode([g], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                p = parse_confidence_prediction(out_text)
                parse_fail += not p.get("parse_success", False)
                out = dict(base, pred_label=p.get("pred_label"), confidence=p.get("confidence"),
                           evidence_support=p.get("evidence_support", ""), parse_success=p.get("parse_success", False),
                           parse_mode=p.get("parse_mode"), raw_output=out_text, reason=p.get("reason", ""),
                           input_tokens=n_in, output_tokens=int(g.shape[-1]), total_tokens=n_in + int(g.shape[-1]),
                           inference_latency_sec=round(lat, 4),
                           retrieval_calls_used=int(ev_row.get("retrieval_calls_for_cache", 0) or 0) if use_ev else 0,
                           used_evidence_count=len(sel), used_evidence_urls=urls,
                           used_evidence_query_types=[e.get("query_type") for e in sel],
                           used_evidence_factcheck_count=sum(is_factcheck_url(u) for u in urls),
                           clip_similarity_norm=row.get("clip_similarity_norm"), u_cross=row.get("u_cross"))
            except Exception as e:
                errors += 1
                out = dict(base, error=repr(e))
            fout.write(json.dumps(out, ensure_ascii=False) + "\n"); fout.flush()
    log = dict(method=method, model_id=a.model_id, feature_path=a.feature_path, evidence_path=a.evidence_path,
               samples=len(rows), errors=errors, parse_failures=parse_fail, max_pixels=MAX_PIXELS, output_path=str(out_path))
    (Path(a.log_dir) / f"{a.run_name}_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(json.dumps(log, ensure_ascii=False))


if __name__ == "__main__":
    main()
