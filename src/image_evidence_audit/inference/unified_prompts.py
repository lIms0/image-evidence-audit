"""Unified No-RAG and RAG prompts with identical instructions and output format."""
from image_evidence_audit.inference.infer_text_rag import cue_to_text, format_evidence

HEAD = """You are a strict image-caption verification classifier.

Choose exactly one label from:
true
miscaptioned
out-of-context

Definitions:
true = the main visible scene supports the claim.
miscaptioned = the image is related to the claim, but an important detail is wrong, unsupported, or suspicious.
out-of-context = the image shows a clearly different situation from the claim.
"""
TAIL = """Do not use external knowledge.

Return only valid JSON with exactly these keys:
{
  "label": "true | miscaptioned | out-of-context",
  "confidence": <a number between 0 and 1>,
  "reason": "one short sentence"
}

Confidence must be a number between 0 and 1.
Do not include markdown.
Do not include any text outside JSON.
"""


def _evidence_block(selected_evidence, use_evidence, hide_url_query):
    if not use_evidence:
        return ""
    return "\n\nRetrieved evidence:\n" + format_evidence(selected_evidence or [], hide_url_query=hide_url_query)


def text_prompt(row, selected_evidence=None, use_evidence=False, hide_url_query=False):
    return (HEAD + """
Use only:
1. the provided visual cues,
2. the CLIP score,
3. the retrieved evidence, if provided.

""" + TAIL + f"""
Claim:
{row.get("claim", "")}

Visual cues:
{cue_to_text(row)}

CLIP:
raw={row.get("clip_similarity_raw")}
normalized={row.get("clip_similarity_norm")}
u_cross={row.get("u_cross")}""" + _evidence_block(selected_evidence, use_evidence, hide_url_query)).strip()


def vlm_prompt(row, selected_evidence=None, use_evidence=False, hide_url_query=False):
    claim = row.get("claim", row.get("caption", ""))
    return (HEAD + """
Use only:
1. the image and the claim,
2. the retrieved evidence, if provided.

""" + TAIL + f"""
Claim:
{claim}""" + _evidence_block(selected_evidence, use_evidence, hide_url_query)).strip()
