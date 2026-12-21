# Data and licences

What this package uses, under which terms, and what it releases. Sources and versions in SOURCES.md and FEASIBILITY.md.

## Model

| Item | Source | Version | Licence | In this package |
|---|---|---|---|---|
| MiniCheck-Flan-T5-Large | https://huggingface.co/lytang/MiniCheck-Flan-T5-Large | revision 96eafd01cee2d16cf81aaa2fb226b14f422a37b3 | MIT (model card tag) | Not included (3.13 GB). Downloaded and converted to safetensors by the steps in environment/README.md. |
| Qwen2.5-7B-Instruct, 4-bit (AMENDMENT-2 audit judge) | ollama tag qwen2.5:7b-instruct-q4_K_M | GGUF Q4_K_M, 7.6B parameters | Apache-2.0 (licence text shipped with the ollama model, read 2026-12-11) | Not included. Pulled into the shared ollama model folder outside the package; only its verdicts (results/test-amendment-2/judge-marks.jsonl, no text) are released. |
| MiniCheck code | https://github.com/Liyan06/MiniCheck | commit b58b9fa | Apache-2.0 (LICENSE read) | No file copied. `src/scorer.py` reimplements its Flan-T5 scoring path; `validate/upstream_rescore.py` runs the upstream code from a separate clone. |

## Datasets

| Dataset | Source | Version | Licence | Released here |
|---|---|---|---|---|
| AggreFact-CNN and AggreFact-XSum (SOTA subsets) | https://github.com/Liyan06/AggreFact | commit f0654b2 | No licence file | Scores, labels and row ids only. No claim or document text, and no seeded claim built from them. |
| AggreFact full release (data/aggre_fact_final.csv, all system groups; AMENDMENT-4 and AMENDMENT-5) | https://github.com/Liyan06/AggreFact | commit f0654b2, sha256 4dc307ee41129e9fd5dfb3b6b4dfb276b22e60b7bde1a3775941cecdb58dce45 (results/freeze-amendment-4.json) | No licence file | Scores, labels, row ids, system names and document hashes only (results/test-amendment-4/). The edited claim texts stay in private/test-a4-seeded-s*.jsonl. |
| WiCE (claim level) | https://github.com/ryokamoi/wice | commit ddeb6c1 | Annotations ODC-BY; code MIT; Wikipedia text CC BY-SA; Common Crawl terms (LICENSE.md read) | Scores, labels and row ids only, to keep one rule for all three datasets. |
| LLM-AggreFact | https://huggingface.co/datasets/lytang/LLM-AggreFact | revision 981dfd0b (metadata only) | CC BY-ND 4.0 (card tag), gated by a terms click-through | Not downloaded, not used. The 10-dataset reproduction is unrun for this reason. |
| NLTK punkt_tab | NLTK data | zip sha256 e57f6418... (FEASIBILITY.md) | Apache-2.0 (nltk) | Not included; downloaded by environment/README.md step 2. |

## Not released

- Seeded claim texts (`private/test-seeded-s0.jsonl` to `s4`, and the AMENDMENT-2 edits of rejected claims, `private/test-seeded-rejected-s0.jsonl` to `s4`), and the audit sheets: they are edited copies of dataset claims, and AggreFact has no licence. The clean rerun rebuilds them from the public data byte for byte.
- The judge's raw replies (`private/judge-raw.jsonl`), kept private with the other run records; the parsed verdicts are in results/test-amendment-2/judge-marks.jsonl.
- The paper PDF and source bundle (arXiv non-exclusive distribution licence).

## Python packages (main ones, licence from installed metadata)

torch 2.8.0 BSD-3-Clause; transformers 4.56.2 Apache-2.0; tokenizers 0.22.2 Apache-2.0; safetensors 0.6.2 Apache-2.0; sentencepiece 0.2.0 Apache-2.0; spaCy 3.8.7 MIT; en_core_web_sm 3.8.0 MIT; nltk 3.9.2 Apache-2.0; numpy 2.2.6, pandas 2.3.3 and scipy 1.16.3 BSD; scikit-learn 1.7.2 BSD-3-Clause (validation environment only); pytest 8.4.2 MIT. Full pins in environment/uv.lock and environment/validate/uv.lock.

## Our code and results

MIT (LICENSE). The score files in results/ hold model scores and dataset row ids that we produced.
