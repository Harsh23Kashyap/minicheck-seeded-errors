# BASELINE_FIDELITY

Sections Reported, Ours and Tolerance were written on 2026-12-09 before any model score existed in this package. Verdict was added after the development run.

## Reported

MiniCheck-FT5 (lytang/MiniCheck-Flan-T5-Large), threshold 0.5, balanced accuracy on the LLM-AggreFact test sets, Table 2 of arXiv:2404.10774v2 (same row in the ACL Anthology version):

| Dataset | Test claims (Table 11) | BAcc |
|---|---|---|
| AggreFact-CNN | 558 | 69.9 |
| AggreFact-XSum | 558 | 74.3 |
| WiCE | 358 | 72.2 |
| Mean of these 3 (derived here, not in Table 2) | 1,474 | 72.1 |
| Mean of all 10 | 12,949 | 74.7 |

The paper reports no validation-split BAcc for MiniCheck-FT5 at threshold 0.5.

## Ours

- Checkpoint: the same released weights (revision 96eafd01), converted once from the pickle to safetensors with a tensor-by-tensor equality check.
- Scoring: `src/scorer.py`, a reimplementation of the upstream flan-t5 path (500-word chunks, "predict: " prompt, token ids 3 and 209, maximum over chunks). Differences: float32 on Apple MPS rather than CUDA; batches mix chunks from different claims, so padding differs; NLTK 3.9.2 `punkt_tab` rather than the `punkt` model of 2024.
- Data: public originals, not the gated LLM-AggreFact files. AggreFact SOTA from github.com/Liyan06/AggreFact @ f0654b2 (`aggre_fact_sota.csv`, `origin` cnndm or xsum); WiCE claim level from github.com/ryokamoi/wice @ ddeb6c1, evidence sentences joined with newlines (the joining rule of LLM-AggreFact is not documented); labels: AggreFact 1 or 0 as released, WiCE `supported` to 1 and `partially_supported` or `not_supported` to 0 (paper Appendix C.2).
- Development slice for this stage: the validation splits only (AggreFact-CNN val 459, AggreFact-XSum val 777, WiCE dev 349; 1,585 claims). No test claim is scored before the seal. The test sizes here are 559, 558 and 358, so AggreFact-CNN has one claim more than Table 11.

## Tolerance

Stated before running.

- Development slice (this stage). There is no published validation figure, so the check is coarse: each dataset's validation BAcc within 8 points of its Table 2 test value, and above 60. Failing this means the scorer or the data mapping is wrong and the seal waits.
- Sealed test reproduction (next stage, pre-registered in PROTOCOL.md). Each of the three test BAcc values within 2.0 points of Table 2, and the 3-dataset mean within 1.5 points of 72.1. A miss larger than that is reported as a discrepancy with its cause investigated (data version first, since the CNN count already differs by one claim), not tuned away.

## Verdict

Development slice: within the coarse tolerance on all three datasets. Run 2026-12-09 08:39 to 09:15 (attempt 2; attempt 1 was stopped at 256 claims for using 22 GB of memory and is kept in results/dev-attempt1/). Scores in results/dev/base-scores.jsonl, receipt results/dev-receipt.json.gz, weights loaded from model.safetensors.

| Dataset | Dev claims (unsupported) | Dev BAcc, threshold 0.5 (95% cluster interval, 4,000 resamples, results/dev/power.json) | Table 2 test BAcc | Difference |
|---|---|---|---|---|
| AggreFact-CNN | 459 (59) | 65.3 (58.6 to 72.0) | 69.9 | minus 4.6 |
| AggreFact-XSum | 777 (383) | 68.4 (65.1 to 71.7) | 74.3 | minus 5.9 |
| WiCE | 349 (234) | 70.5 (65.5 to 75.4) | 72.2 | minus 1.7 |
| Mean of 3 | 1,585 | 68.1 | 72.1 (derived mean of the three Table 2 cells) | minus 4.0 |

Each value is within 8 points of its Table 2 test value and above 60, so the scorer and the data mapping pass the pre-stated development check and the seal goes ahead. All three are below the test values. The paper reports no validation figures, so this does not show whether the validation splits are harder or our scorer is lower; the sealed test run decides that against the 2.0-point tolerance. The AggreFact-XSum gap of 5.9 points on validation is the most likely to miss on test; if it does, the data version is checked first (per Tolerance), with no change to the threshold or the scorer.

Timing on MPS: 0.71 seconds per base claim (1,124 s for 1,585 claims, 2,676 chunks), 4 chunks per forward pass, peak footprint 8.5 GB.
