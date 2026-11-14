"""Launch model inference. --unified preserves the evidence-only prompt change."""

import runpy
import sys

TARGETS = {
    "text-no-rag": "infer_text_no_rag",
    "text-rag": "infer_text_rag",
    "qwen-vl": "infer_qwen25vl",
    "other-vlm": "infer_vlm_generic",
    "score-labels": "score_label_probs",
    "reparse": "reparse_outputs",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python scripts/run_verifiers.py <command> [--unified] [module arguments]")
        print("Commands: " + ", ".join(TARGETS))
        return
    command = sys.argv[1]
    if command not in TARGETS:
        raise SystemExit("Unknown command; use --help for choices")
    target = TARGETS[command]
    args = sys.argv[2:]
    unified = "--unified" in args
    args = [a for a in args if a != "--unified"]
    if unified:
        if command == "reparse":
            raise SystemExit("Unified prompts apply to inference and scoring, not reparsing")
        from image_evidence_audit.inference.run_with_unified_prompts import main as unified_main
        unified_main(target, args)
    else:
        sys.argv = [target] + args
        runpy.run_module("image_evidence_audit.inference." + target, run_name="__main__")


if __name__ == "__main__":
    main()
