# Does Retrieval Verify the Image? Auditing Evidence Use in Image-Text Verification

SoHee Lim, Juyoung Kim, Sujin Park, Junseo Jang, Sang-Min Choi, and Gun-Woo Kim

WSDM 2027 · Short paper · [DOI 10.1145/3862322.3877502](https://doi.org/10.1145/3862322.3877502)

We study how retrieved evidence affects zero-shot image–text verification on VERITE and MMFakeBench. We examine three confounds in one retrieval pipeline (acceptance rules, label priors and fact-checking leakage) and explore how retrieval affects out-of-context (OOC) detection.

## Repository layout

```text
splits/                     Sample IDs, labels, and dev/test assignments
scripts/                    Data preparation, retrieval, inference, analysis
src/image_evidence_audit/
  data/                     Dataset preparation
  features/                 Image-derived cues and CLIP scores
  retrieval/                Search and evidence filtering
  inference/                Text and vision-language verifiers
  calibration/              Label-probability calibration
  routing/                  Confidence-based and random triggers
  analyses/                 Confound, leakage, OOC, and image-swap analyses
tests/                      Regression checks
requirements.txt
pyproject.toml
LICENSE
```

Run commands from the repository root. Dataset files, model weights, retrieved text, and inference outputs are not included.

## Environment

Python 3.10 or newer is required. Install a PyTorch build compatible with your CUDA setup before installing the package dependencies.

```bash
conda create -n evidence-audit python=3.10 -y
conda activate evidence-audit
# Install CUDA-compatible PyTorch first, following the official PyTorch instructions.
pip install -r requirements.txt
pip install -e . --no-deps
pip install pytest
python -m pytest -q tests
```

Text-verifier model weights are expected under `models/local_models/`; see the model mapping in `src/image_evidence_audit/inference/infer_text_no_rag.py`. Other VLMs use Hugging Face model IDs or the `QWEN_VL_MODEL` environment variable. Check each inference command's `--help` output for its arguments.

## Data and splits

- **VERITE:** obtain the dataset from its official distribution and store it under `data/VERITE/`.
- **MMFakeBench:** obtain access under the dataset's non-commercial research terms. Local files belong under `data/MMFakeBench/`, with processed files under `data/MMFB/`.
- **Paper splits:** `splits/verite_splits.csv` contains 172 development and 675 test samples; `splits/mmfakebench_splits.csv` contains 150 development and 900 test samples.

Use the provided split IDs for paper comparisons. Generating new random splits does **not** reproduce the reported experiments. The scripts provide data preparation and feature extraction commands:

```bash
python scripts/prepare_data.py --help
python scripts/prepare_data.py verite --help
python scripts/prepare_data.py mmfb --help
```

For VERITE, after preparing `verite_stage1_features.jsonl`, the published split can be applied with:

```bash
mkdir -p data/VERITE/processed/full_usable/splits_gemini
python scripts/prepare_data.py split-files \
  --split_path splits/verite_splits.csv \
  --feature_path data/VERITE/processed/full_usable/verite_stage1_features.jsonl \
  --evidence_path data/VERITE/processed/full_usable/retrieved_evidence_brave_q4_k10.jsonl \
  --out_dir data/VERITE/processed/full_usable/splits_gemini
```

The MMFakeBench data pipeline uses the `MMFB` directory for processed outputs. Verify that prepared sample IDs match `splits/mmfakebench_splits.csv` before using them in analysis.

## Retrieval

The experiments use a shared offline cache generated with Gemini 3.5 Flash and Google Search grounding. For VERITE:

```bash
python scripts/build_evidence.py queries \
  --feature_path data/VERITE/processed/full_usable/verite_stage1_features.jsonl \
  --out_path data/VERITE/processed/full_usable/verite_retrieval_queries_q4.jsonl

python scripts/build_evidence.py retrieve \
  --model gemini-3.5-flash \
  --project YOUR_VERTEX_PROJECT \
  --query_path data/VERITE/processed/full_usable/verite_retrieval_queries_q4.jsonl \
  --out_path data/VERITE/processed/full_usable/retrieved_evidence_brave_q4_k10.jsonl
```

The analysis scripts use the historical filename `brave_q4_k10`. We generated the cache with Gemini and Google Search grounding. Repeating a search can return different results. To reproduce the paper's comparisons, preserve missing and failed queries in the original cache.

### Evidence URLs

We provide a [URL export script](scripts/export_evidence_urls.py). The original retrieval cache and URL lists are not distributed. To extract links from a local VERITE cache, run

```bash
python scripts/export_evidence_urls.py \
  --evidence_path data/VERITE/processed/full_usable/retrieved_evidence_brave_q4_k10.jsonl \
  --output "$HOME/evidence-review/verite_cache_urls.csv"
```

The CSV records each nonempty URL with its sample ID and one-based rank in the cached evidence list. For MMFakeBench, use its cache under `data/MMFB/` and a separate output file.

Filtering and ranking can change which evidence reaches the verifier. To identify the links selected for a particular run, read `used_evidence_urls` in that run's local prediction file.

## Verifiers and calibration

```bash
# No-RAG text verifier
python scripts/run_verifiers.py text-no-rag \
  --data_path data/VERITE/processed/full_usable/splits_gemini/verite_stage1_features_test.jsonl \
  --model_tag llama31_8b \
  --run_name llama31_8b_slm_only_confidence_test_v2 \
  --out_dir outputs/VERITE/full_usable/main_comparison/slm_only

# RAG text verifier, excluding fact-checking sources
python scripts/run_verifiers.py text-rag \
  --feature_path data/VERITE/processed/full_usable/splits_gemini/verite_stage1_features_test.jsonl \
  --evidence_path data/VERITE/processed/full_usable/splits_gemini/retrieved_evidence_brave_q4_k10_test.jsonl \
  --model_tag llama31_8b \
  --run_name llama31_8b_always_rag_confidence_test_gemini_nofc_v2 \
  --out_dir outputs/VERITE/full_usable/main_comparison/always_rag \
  --exclude_factcheck_domains
```

The `other-vlm` and `qwen-vl` commands also accept `--exclude_factcheck_domains`. Pass `--unified` after the entry-point command to run unified prompts, whose No-RAG and RAG instructions differ only by the appended evidence block:

```bash
python scripts/run_verifiers.py text-rag --unified --help
python -m image_evidence_audit.inference.run_with_unified_prompts --show
```

Label probabilities are computed by teacher forcing and calibrated on development predictions. When scoring a `nofc` RAG run, **also pass `--exclude_factcheck_domains` to `score-labels`** (or supply an identically filtered evidence cache); otherwise inference and calibration use different evidence. Match `--max_evidence`, `--evidence_order`, and `--hide_url_query` to the inference run where applicable.

```bash
python scripts/run_verifiers.py score-labels --help
python -m image_evidence_audit.calibration.label_calibration --help
```

The analysis scripts expect the original output naming patterns, including `_reparsed.jsonl` and `_calp_reparsed.jsonl`, under the documented `outputs/` directories.

## Analyses

After generating the required predictions, label scores, calibrated outputs, and evidence files:

```bash
python scripts/reproduce_results.py --help
python scripts/reproduce_results.py acceptance
python scripts/reproduce_results.py main
python scripts/reproduce_results.py main-unified
python scripts/reproduce_results.py leakage
python scripts/reproduce_results.py ooc-unified
python scripts/reproduce_results.py swap
```

The main analyses include paired bootstrap confidence intervals (10,000 resamples), group-level resampling for VERITE, sample-level resampling for MMFakeBench, and Holm correction over 12 main comparisons. Additional scripts cover empty/shuffled evidence, random triggering, and confidence diagnostics.

### Experimental details

- **Evidence counts (Section 4.3).** Filtering out fact-checking sources reduced the evidence count for 319 of the 675 VERITE test samples. The [count control](src/image_evidence_audit/retrieval/make_count_matched_cache.py) kept fact-checking items and randomly removed other items from the top five. It matched the reduction exactly for 247 samples. For the remaining 72, it removed all available non-fact-checking items from the top five. The reported differences of +0.007 for Qwen3-VL-8B and +0.003 for InternVL3.5-8B compare the original calibrated gains with the control across all 675 samples. Neither difference was statistically significant.
- **Unified prompts (Sections 5 and 6).** We used unified prompts for the [controlled re-evaluation](src/image_evidence_audit/analyses/unified_controlled_reeval.py), the [caption–evidence overlap analysis](src/image_evidence_audit/analyses/unified_ooc_vs_overlap.py) in Figure 2, and the [VERITE image-swap analysis](src/image_evidence_audit/analyses/unified_image_swap.py) in Table 3. The image-swap follow-up was exploratory.

## Fact-checking filter audit

The original inference and offline-analysis scripts contain **different fact-checking domain lists** (25 and 40 entries). This repository preserves both definitions because changing either without checking the original evidence and predictions could change the reported results. Before treating the `nofc` experiments as reproduced, check the effect on the original caches:

```bash
python scripts/check_factcheck_filters.py --evidence_path \
  data/VERITE/processed/full_usable/retrieved_evidence_brave_q4_k10.jsonl \
  data/MMFB/processed/full_usable/retrieved_evidence_brave_q4_k10.jsonl
```

The script reports whether the filters select different top-five evidence items, including refills from later results. It does not modify the cache or predictions. If differences occur, reconcile the definition against the original experiment records and rerun affected predictions, label scoring, and analyses before publishing final numerical claims.

## Reproducibility notes

This repository contains the code and the dataset splits. Exact reproduction of the reported comparisons also requires access to the benchmark datasets, model weights and original retrieval cache. We do not distribute the complete prediction files or run logs. The code has passed syntax and lightweight regression checks. End-to-end reproduction of the paper tables with the released code has not been verified.

## License

The repository code is available under the [MIT License](LICENSE). The [paper](https://doi.org/10.1145/3862322.3877502) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Datasets, models and third-party content retain their respective licenses.
