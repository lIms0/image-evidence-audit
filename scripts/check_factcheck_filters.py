"""Check whether inference and analysis fact-check filters select different evidence."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
INFERENCE_SOURCE = ROOT / "src/image_evidence_audit/inference/infer_text_rag.py"
ANALYSIS_SOURCE = ROOT / "src/image_evidence_audit/analyses/offline_reanalysis.py"


def read_patterns(path, variable):
    """Read a literal pattern list without importing model dependencies."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == variable
            for target in node.targets
        ):
            patterns = ast.literal_eval(node.value)
            if not isinstance(patterns, list) or not all(
                isinstance(pattern, str) for pattern in patterns
            ):
                raise ValueError(f"Invalid {variable} in {path}")
            return patterns
    raise ValueError(f"Missing {variable} in {path}")


def is_factcheck(url, patterns):
    parsed = urlparse(str(url or "").lower())
    host_path = parsed.netloc.replace("www.", "") + parsed.path
    return any(pattern in host_path for pattern in patterns)


def selection(evidence, patterns, maximum):
    return [
        (index, item.get("url"))
        for index, item in enumerate(evidence)
        if not is_factcheck(item.get("url"), patterns)
    ][:maximum]


def audit(paths, maximum=5):
    inference = read_patterns(INFERENCE_SOURCE, "FACTCHECK_DOMAIN_PATTERNS")
    analysis = read_patterns(ANALYSIS_SOURCE, "FC_DOMAINS")
    counts = Counter()
    examples = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                sample = json.loads(line)
                sample_id = sample.get("sample_id", sample.get("id"))
                evidence = sample.get("evidence") or []
                if not isinstance(evidence, list):
                    raise ValueError(f"Invalid evidence in {path}:{line_number}")
                counts["samples"] += 1
                counts["evidence_items"] += len(evidence)
                differing = [
                    index for index, item in enumerate(evidence)
                    if is_factcheck(item.get("url"), inference)
                    != is_factcheck(item.get("url"), analysis)
                ]
                if differing:
                    counts["samples_with_different_url_classification"] += 1
                    counts["differently_classified_urls"] += len(differing)
                    if any(index < maximum for index in differing):
                        counts["samples_with_top5_classification_difference"] += 1
                if selection(evidence, inference, maximum) != selection(evidence, analysis, maximum):
                    counts["samples_with_different_nofc_prompt_evidence"] += 1
                    if len(examples) < 10:
                        examples.append(str(sample_id))
    return {
        "inference_patterns": len(inference),
        "analysis_patterns": len(analysis),
        "max_evidence": maximum,
        **dict(counts),
        "example_sample_ids_with_different_prompt_evidence": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence_path", nargs="+", required=True,
                        help="Original retrieval cache JSONL file(s)")
    parser.add_argument("--max_evidence", type=int, default=5)
    args = parser.parse_args()
    if args.max_evidence < 1:
        parser.error("--max_evidence must be at least 1")
    print(json.dumps(audit(args.evidence_path, args.max_evidence), indent=2))


if __name__ == "__main__":
    main()
