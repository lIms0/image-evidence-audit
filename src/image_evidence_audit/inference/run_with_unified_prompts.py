"""Run original inference commands with the unified evidence-only prompt change."""

import importlib
import sys

TARGETS = {
    "infer_text_no_rag", "infer_text_rag", "infer_qwen25vl",
    "infer_vlm_generic", "score_label_probs",
}


def configure_prompts():
    from image_evidence_audit.inference import unified_prompts
    from image_evidence_audit.inference import infer_text_no_rag, infer_text_rag, infer_qwen25vl

    infer_text_no_rag.build_prompt = (
        lambda row: unified_prompts.text_prompt(row, None, False)
    )
    infer_text_rag.build_prompt = (
        lambda row, evidence, hide_url_query=False:
        unified_prompts.text_prompt(row, evidence, True, hide_url_query)
    )
    infer_qwen25vl.build_vlm_prompt = unified_prompts.vlm_prompt


def show_prompts():
    from image_evidence_audit.inference import unified_prompts

    sample = {
        "claim": "A person is standing in a park.",
        "parsed_visual_cues": {"generated_caption": "A person in a park"},
        "clip_similarity_raw": 0.5,
    }
    evidence = [{"title": "Example", "snippet": "A person is standing in a park.", "url": "https://example.org"}]
    for kind, without, with_evidence in [
        ("text", unified_prompts.text_prompt(sample), unified_prompts.text_prompt(sample, evidence, True)),
        ("VLM", unified_prompts.vlm_prompt(sample), unified_prompts.vlm_prompt(sample, evidence, True)),
    ]:
        assert with_evidence.startswith(without)
        assert with_evidence[len(without):].lstrip().startswith("Retrieved evidence:")
        print(f"[{kind}] Prompts differ only by the appended evidence block: PASS")
        print(without)
        print(with_evidence)


def main(target=None, argv=None):
    if target is None:
        if len(sys.argv) < 2:
            raise SystemExit("Usage: python -m image_evidence_audit.inference.run_with_unified_prompts <inference_module> [arguments] | --show")
        target, argv = sys.argv[1], sys.argv[2:]
    if target == "--show":
        show_prompts()
        return
    if target not in TARGETS:
        raise SystemExit(f"Unknown inference module: {target}. Options: {', '.join(sorted(TARGETS))}")

    configure_prompts()
    module = importlib.import_module("image_evidence_audit.inference." + target)
    if hasattr(module, "build_vlm_prompt"):
        from image_evidence_audit.inference import unified_prompts
        module.build_vlm_prompt = unified_prompts.vlm_prompt
    old_argv = sys.argv
    try:
        sys.argv = [target] + list(argv or [])
        module.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
