"""Run Qwen2.5-VL verification with optional retrieved evidence."""
import argparse, json, os, sys, time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from image_evidence_audit.inference.parse_confidence import parse_confidence_prediction
from image_evidence_audit.inference.infer_text_rag import select_evidence, format_evidence, is_factcheck_url, load_jsonl_by_id
from image_evidence_audit.inference.qwen25vl_helpers import resolve_image_path

MODEL_NAME = os.environ.get("QWEN_VL_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
MODEL_TAG = os.environ.get("QWEN_VL_TAG", "qwen25vl_3b")
MAX_PIXELS = 1024 * 28 * 28

JSON_SLM = """{{
  "label": "true | miscaptioned | out-of-context",
  "confidence": <a number between 0 and 1>,
  "reason": "one short sentence"
}}"""
JSON_RAG = """{{
  "label": "true | miscaptioned | out-of-context",
  "confidence": <a number between 0 and 1>,
  "evidence_support": "supports | contradicts | insufficient",
  "reason": "maximum 8 words"
}}"""


def build_vlm_prompt(row, selected_evidence=None, use_evidence=False, hide_url_query=False):
    claim = row.get("claim", row.get("caption", ""))
    if not use_evidence:
        return f"""
You are a strict image-caption verification classifier.

Choose exactly one label from:
true
miscaptioned
out-of-context

Definitions:
true = the main visible scene supports the claim.
miscaptioned = the image is related to the claim, but an important detail is wrong, unsupported, or suspicious.
out-of-context = the image shows a clearly different situation from the claim.

Use only the image and the claim.
Do not use external knowledge.

Return only valid JSON with exactly these keys:
{JSON_SLM.format()}

Confidence must be a number between 0 and 1.
Do not include markdown.
Do not include any text outside JSON.

Claim:
{claim}
""".strip()
    evidence_text = format_evidence(selected_evidence or [], hide_url_query=hide_url_query)
    return f"""
You are a strict image-caption verification classifier.

Classify the claim using:
1. the image,
2. retrieved textual evidence.

Choose exactly one label from:
true
miscaptioned
out-of-context

Definitions:
true = the claim is supported by the image and retrieved evidence.
miscaptioned = the image is related to the claim, but an important detail is wrong, unsupported, or suspicious.
out-of-context = the image shows a clearly different situation from the claim, or retrieved evidence suggests the image belongs to a different context.

Use only the image and retrieved evidence.
Do not use external knowledge beyond the retrieved evidence.

Return only valid JSON with exactly these keys:
{JSON_RAG.format()}

Confidence must be a number between 0 and 1.
evidence_support means whether the retrieved evidence supports the selected label.
Do not include markdown.
Do not include any text outside JSON.
The reason must be very short, maximum 8 words.

Claim:
{claim}

Retrieved evidence:
{evidence_text}
""".strip()


def load_processor_model(local_files_only=True):
    processor = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=local_files_only, max_pixels=MAX_PIXELS)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto", local_files_only=local_files_only)
    model.eval()
    return processor, model


def vlm_messages(image_path, prompt):
    return [{"role": "user", "content": [{"type": "image", "image": image_path, "max_pixels": MAX_PIXELS}, {"type": "text", "text": prompt}]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_path", required=True)
    ap.add_argument("--evidence_path", default=None, help="Omit for No-RAG inference")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_dir", required=True)
    ap.add_argument("--max_evidence", type=int, default=5)
    ap.add_argument("--exclude_factcheck_domains", action="store_true")
    ap.add_argument("--hide_url_query", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    use_ev = a.evidence_path is not None
    rows = [json.loads(l) for l in open(a.feature_path, encoding="utf-8") if l.strip()][: a.limit]
    ev_by_id = load_jsonl_by_id(a.evidence_path) if use_ev else {}
    Path(a.out_dir).mkdir(parents=True, exist_ok=True); Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out_dir) / f"{a.run_name}.jsonl"
    print("feature:", a.feature_path, "| evidence:", a.evidence_path, "| samples:", len(rows), "| out:", out_path)

    processor, model = load_processor_model()
    method = f"{MODEL_TAG}_rag_confidence" if use_ev else f"{MODEL_TAG}_vlm_only_confidence"
    errors = parse_fail = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for row in tqdm(rows, desc=method):
            sid = row.get("sample_id", row.get("id"))
            ev_row = ev_by_id.get(str(sid), {}) if use_ev else {}
            sel = select_evidence(ev_row, max_evidence=a.max_evidence, exclude_factcheck=a.exclude_factcheck_domains) if use_ev else []
            urls = [e.get("url") for e in sel]
            base = {"id": sid, "sample_id": row.get("sample_id"), "pair_id": row.get("pair_id"), "method": method,
                    "model_tag": MODEL_TAG, "model_path": MODEL_NAME, "gold_label": row.get("label")}
            try:
                img = resolve_image_path(row)
                msgs = vlm_messages(img, build_vlm_prompt(row, sel, use_ev, a.hide_url_query))
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(msgs)
                inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True,
                                   return_tensors="pt").to(model.device)
                n_in = int(inputs["input_ids"].shape[-1]); t0 = time.time()
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
                lat = time.time() - t0
                g = gen[0][n_in:]
                out_text = processor.batch_decode([g], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                p = parse_confidence_prediction(out_text)
                parse_fail += not p.get("parse_success", False)
                out = dict(base, pred_label=p.get("pred_label"), confidence=p.get("confidence"),
                           evidence_support=p.get("evidence_support", ""), parse_success=p.get("parse_success", False),
                           parse_mode=p.get("parse_mode"), raw_output=out_text, reason=p.get("reason", ""),
                           image_path=row.get("image_path"), abs_image_path=img,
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
    log = dict(method=method, feature_path=a.feature_path, evidence_path=a.evidence_path, samples=len(rows),
               errors=errors, parse_failures=parse_fail, max_pixels=MAX_PIXELS, output_path=str(out_path))
    (Path(a.log_dir) / f"{a.run_name}_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(json.dumps(log, ensure_ascii=False))


if __name__ == "__main__":
    main()
