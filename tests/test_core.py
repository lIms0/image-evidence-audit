"""Critical controls; can be run without the image datasets or model weights."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from image_evidence_audit.analyses.offline_reanalysis import apply_policy, is_fc
from image_evidence_audit.inference.parse_confidence import parse_confidence_prediction


def test_acceptance_rules_do_not_change_trigger_membership():
    df = pd.DataFrame({
        "slm": ["true", "true", "miscaptioned"],
        "rag": ["out-of-context", "miscaptioned", "true"],
        "rag_valid": [True, True, False],
        "support": ["insufficient", "supports", "supports"],
    })
    gate, a_gate = apply_policy(df, [True, True, True], "gate")
    overwrite, a_overwrite = apply_policy(df, [True, True, True], "overwrite")
    assert list(gate) == ["true", "miscaptioned", "miscaptioned"]
    assert list(overwrite) == ["out-of-context", "miscaptioned", "miscaptioned"]
    assert list(a_gate) == [False, True, False]
    assert list(a_overwrite) == [True, True, False]


def test_fact_checking_filter_recognizes_domains_and_paths():
    assert is_fc("https://www.snopes.com/fact-check/example/")
    assert is_fc("https://www.reuters.com/fact-check/example/")
    assert not is_fc("https://example.org/reports/example")


def test_json_prediction_parser_keeps_label_and_confidence():
    row = parse_confidence_prediction('{"label": "out-of-context", "confidence": 0.7, "reason": "mismatch"}')
    assert row["parse_success"]
    assert row["pred_label"] == "out-of-context"
    assert row["confidence"] == 0.7


def test_published_split_counts_and_no_group_overlap():
    split_dir = Path(__file__).resolve().parents[1] / "splits"
    with (split_dir / "verite_splits.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert Counter(row["split"] for row in rows) == {"dev": 172, "test": 675}
    dev = {r["image_group"] for r in rows if r["split"] == "dev"}
    test = {r["image_group"] for r in rows if r["split"] == "test"}
    assert not (dev & test)
    with (split_dir / "mmfakebench_splits.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert Counter(row["split"] for row in rows) == {"dev": 150, "test": 900}


def test_unified_prompts_append_only_the_evidence_block(monkeypatch):
    """Check the key prompt control without loading GPU inference dependencies."""
    import importlib.util
    import sys
    import types

    module_name = "image_evidence_audit.inference.infer_text_rag"
    stub = types.ModuleType(module_name)
    stub.cue_to_text = lambda row: "Image-only description"
    stub.format_evidence = lambda evidence, hide_url_query=False: "A retrieved snippet"
    monkeypatch.setitem(sys.modules, module_name, stub)

    path = Path(__file__).resolve().parents[1] / "src/image_evidence_audit/inference/unified_prompts.py"
    spec = importlib.util.spec_from_file_location("_prompt_test", path)
    prompts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts)

    sample = {"claim": "Example caption", "clip_similarity_raw": 0.5}
    for build in (prompts.text_prompt, prompts.vlm_prompt):
        without = build(sample)
        with_evidence = build(sample, [{"title": "Evidence"}], True)
        assert with_evidence.startswith(without)
        assert with_evidence[len(without):].lstrip().startswith("Retrieved evidence:")


def test_nofc_options_are_exposed_for_vlm_and_label_scoring():
    import ast

    source_root = Path(__file__).resolve().parents[1] / "src/image_evidence_audit/inference"
    for filename in ("infer_vlm_generic.py", "score_label_probs.py"):
        tree = ast.parse((source_root / filename).read_text(encoding="utf-8"))
        flags = {
            arg.value for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "add_argument"
            for arg in call.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        }
        assert "--exclude_factcheck_domains" in flags
        assert "--max_evidence" in flags


def test_split_ids_are_unique_and_balanced():
    split_dir = Path(__file__).resolve().parents[1] / "splits"
    for filename, counts in [
        ("verite_splits.csv", {"dev": 172, "test": 675}),
        ("mmfakebench_splits.csv", {"dev": 150, "test": 900}),
    ]:
        with (split_dir / filename).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = [row["sample_id"] for row in rows]
        assert len(ids) == len(set(ids))
        assert dict(Counter(row["split"] for row in rows)) == counts
        assert all(row["label"] in {"true", "miscaptioned", "out-of-context"} for row in rows)


def test_url_export_does_not_include_snippets(tmp_path):
    import importlib.util
    import json

    root = Path(__file__).resolve().parents[1]
    src = root / "scripts/export_evidence_urls.py"
    spec = importlib.util.spec_from_file_location("_export_urls_test", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text(json.dumps({
        "sample_id": "sample_1",
        "evidence": [
            {"url": "https://example.org/1", "snippet": "DO_NOT_RELEASE"},
            {"url": "https://example.org/2", "snippet": "DO_NOT_RELEASE"},
        ],
    }) + "\n", encoding="utf-8")
    output = tmp_path / "urls.csv"
    assert module.export_urls(evidence, output) == 2
    content = output.read_text(encoding="utf-8")
    assert "DO_NOT_RELEASE" not in content
    assert "https://example.org/1" in content


def test_factcheck_audit_flags_selection_changes_without_model_import(tmp_path):
    import importlib.util
    import json

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/check_factcheck_filters.py"
    spec = importlib.util.spec_from_file_location("_factcheck_audit_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    evidence = tmp_path / "sample.jsonl"
    evidence.write_text(json.dumps({
        "sample_id": "sample_1",
        "evidence": [
            {"url": "https://healthfeedback.org/example"},
            {"url": "https://example.org/article"},
            {"url": "https://example.com/article"},
        ],
    }) + "\n", encoding="utf-8")
    report = module.audit([evidence], maximum=2)
    assert report["inference_patterns"] == 25
    assert report["analysis_patterns"] == 40
    assert report["samples_with_different_url_classification"] == 1
    assert report["samples_with_different_nofc_prompt_evidence"] == 1
    assert report["example_sample_ids_with_different_prompt_evidence"] == ["sample_1"]
