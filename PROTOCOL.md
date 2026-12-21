# PROTOCOL: are seeded errors a valid stand-in for natural ones when checking with MiniCheck-FT5?

## Status at registration

UNRUN; locally frozen by `prt seal` on 2026-12-09 (results/freeze.json). No test claim of any of the three datasets had been scored when this file was sealed. Before the seal, the development slice (validation splits, 1,585 claims, and 1,600 seeded edits of them) was scored for timing, the fidelity check and the discriminating-power check (results/dev/, results/exposure-ledger.md). One design change followed from that check and is recorded under Analysis plan: the projected interval cannot confirm a tie at the 5-point margin, so a tie verdict is not available at this cohort size and that outcome is reported as inconclusive.

## Question

When known errors are inserted into claims that MiniCheck-FT5 accepts as supported, does the checker catch them at the same rate as the natural, human-labelled errors in LLM output on the same datasets? And does the error-seeding estimate of missed errors (the seeded catch rate used to scale up the caught natural errors) recover the true number of natural errors the checker misses?

This is question 2 of the study plan: how to measure what a checker misses without the correct answers.

## Hypothesis

MiniCheck-FT5 cross-encodes the claim with each document chunk. A local edit leaves most of the claim matched to the document while one token contradicts a token the document contains; natural errors on these datasets are mostly unsupported additions or inferences without one contradicting token. Prediction: seeded recall exceeds natural recall by at least 10 points (dataset macro average), so the error-seeding estimator undercounts natural errors and underestimates misses.

## Data

- AggreFact-CNN and AggreFact-XSum: SOTA subset of github.com/Liyan06/AggreFact @ f0654b245232cd724d5caa5db4950abfb12d795e, file `data/aggre_fact_sota.csv` (sha256 41084544be2303909cedd0fbea40f7322d5ac058d699179a6d80d43d76e5aba4), `cut == test`, split by `origin`. Label 1 supported, 0 unsupported.
- WiCE claim level: github.com/ryokamoi/wice @ ddeb6c183665e2a20c5f03c5aa07f03888b9870f, `data/entailment_retrieval/claim/test.jsonl` (sha256 4c91b9e9590cfcd8f8a0f7288b5ff315af8ade946d7bf26f50fbd671bb86dbe8). Evidence sentences joined with newlines. `supported` is 1; `partially_supported` and `not_supported` are 0.
- Checker: lytang/MiniCheck-Flan-T5-Large revision 96eafd01cee2d16cf81aaa2fb226b14f422a37b3 converted to safetensors (hashes in FEASIBILITY.md).
- The gated LLM-AggreFact release is not used. Texts stay in the shared cache; only row ids, labels and scores enter results/.

## Evaluation cohort

Fixed now: every test row of the three datasets (559 + 558 + 358 = 1,475 claims). Natural errors: all test rows with label 0 (57 + 273 + 247 = 577). Seeded errors: for every test row with label 1 that the checker accepts (score > 0.5), every edit type that applies under `src/seed.py` with edit seed 0 (primary) and seeds 1 to 4 (spread). No row is dropped after scoring. The development slice (validation splits, 1,585 claims) was used before the seal for timing, the fidelity check and the discriminating-power check, and is not part of the cohort.

## Methods

1. Score all 1,475 test claims with `src/scorer.py` (MiniCheck-FT5 mechanism, threshold 0.5, float32 on MPS, 4 chunks per forward pass, MPS cache released after every scoring call; peak footprint 8.5 GB on the development slice).
2. Build seeded claims from accepted supported claims with four deterministic edits: number change (non-year integer to a value absent from the document), date shift (year by 3 to 7, or month or weekday name), same-document entity swap (spaCy en_core_web_sm 3.8.0; same label, entity from the document not in the claim), negation (insert "not" after the first auxiliary; skip already negated claims).
3. Before seeded claims are scored, draw an audit sheet of 50 edits per type (seed 20261209) into private/audit-sheet.jsonl with no scores attached. A reader marks each edit as a real error (the document does not support the edited claim) or not, blind to the checker's output.
4. Score the seeded claims, then compute the endpoints below.

## Control

- For the gap: natural errors from the same three test sets, scored by the same checker at the same threshold. The comparison is within dataset, so differences between datasets do not enter the primary endpoint.
- For the miss estimate: the strongest label-free alternative that uses the same information, the checker's own probabilities. The estimated misses are the sum of (1 minus support probability) over accepted claims, which is correct if the checker is calibrated.

## Primary endpoint

Gap = mean over the three datasets of (seeded recall minus natural recall), where recall is the share of unsupported claims scored at or below 0.5. Edit seed 0. Numerical target from the hypothesis: gap of at least +10 points with the 95% interval above 0.

## Analysis plan

- Independent unit: the source document. Seeded claims share documents with natural claims and with each other, so all intervals come from a document-cluster bootstrap (resample documents with replacement, keep all their claims), 10,000 resamples, percentile 95% interval. Per-type recall also gets a Wilson 95% interval (claims treated as independent, labelled as such).
- Minimum detectable effect: 2.8 times the projected test-cohort standard error of the gap (80% power at alpha 0.05), from `scripts/power_check.py` on the development slice (results/dev/power.json). Each dataset's natural and seeded arms were bootstrapped by document (4,000 resamples) and their variances scaled to the test counts (natural errors 57, 273, 247; supported claims 502, 285, 111). Projected test standard error of the macro gap: 2.9 points, so the minimum detectable effect is 8.2 points, below the +10-point target. The development gap itself was +13.1 points (95% cluster interval 7.6 to 18.6; per dataset +40.4, +11.0 and minus 12.2 points for AggreFact-CNN, AggreFact-XSum and WiCE).
- Design decision from that check, made before the seal: 1.96 times the projected standard error is 5.8 points (5.1 for the natural-count-weighted gap), wider than the 5-point equivalence margin. Neither pooling edit seeds (the negation edit has no random choice, so seeds 1 to 4 repeat it) nor a weighting change brings it under 5. The tie outcome is therefore dropped: a result whose interval includes 0 is reported as inconclusive, not as equivalence. The margin is not widened to make a tie reachable. Adding TofuEval would raise the natural-error count but its documents must first be rebuilt (Unrun).
- Ordering check: the paper's between-dataset BAcc differences are 2.1 to 4.4 points; on the development slice their cluster intervals are 12 to 16 points wide and all include 0, and the XSum minus WiCE difference has the opposite sign (minus 2.1 against +2.1). This cohort cannot show the paper's dataset ordering, so the reproduction is judged on the absolute values against Table 2 (BASELINE_FIDELITY.md), not on the ordering.
- Discordant floor: a dataset enters the primary macro average only if it has at least 30 natural errors and 30 seeded edits; an edit type is reported on its own only with at least 20 edits.
- Equivalence margin: plus or minus 5 points, kept for reference only (see the design decision above; no tie verdict at this cohort size).
- Decision rule: hypothesis supported if gap at least +10 and the interval excludes 0; reversed if gap at most minus 10 and the interval excludes 0; a gap between 0 and +10 (or 0 and minus 10) with the interval excluding 0 is reported as a smaller effect in that direction; anything else inconclusive.
- Seeds: edit seeds 0 to 4 (each with its own bootstrap seed); seed 0 is primary, seeds 1 to 4 report the spread.

## Secondary measures

1. Reproduction: test BAcc per dataset against Table 2 (tolerance in BASELINE_FIDELITY.md: 2.0 points each, 1.5 points for the mean of 72.1).
2. Per-dataset natural and seeded recall with intervals; per-type seeded recall with Wilson intervals.
3. Error-seeding estimate of total misses (sum over datasets of caught natural / seeded recall minus caught natural) against the true count of label-0 claims the checker accepts; same for the probability control. Report each estimate's ratio to the truth with a cluster-bootstrap interval.
4. Audit validity per type (share of 50 audited edits that are real errors, Wilson interval) and a sensitivity analysis of the gap that drops any type with validity below 80%.
5. Spread of the gap over edit seeds 0 to 4.
6. The natural-count-weighted gap (weight per dataset proportional to its natural errors) with its cluster interval, computed by the same code as the primary.
7. Per-dataset gap (seeded minus natural recall) with a 10,000-resample document-cluster interval, computed from the score files by the validation script. The development slice showed the datasets disagree in sign, so the macro average is read together with these three values.

## Costs

Inference only on the M4 Pro (MPS, float32). Development slice: 1,585 base claims (2,676 chunks) in 1,124 s and 1,600 seeded claims (2,281 chunks) in 892 s, peak footprint 8.5 GB. Projected test run: about 19 minutes for the 1,475 base claims plus about 14 minutes per edit seed (5 seeds), plus about 4 minutes of bootstrap per seed at 10,000 resamples, so about 1 hour 50 minutes. Disk: 3.4 GB of weights in the shared cache, results under 50 MB.

## Rerun tolerance

A clean rerun from an empty results directory must reproduce every base score within 1e-4 absolute and the primary gap within 0.5 points. Larger differences are reported and investigated (MPS kernel nondeterminism first).

## Failure handling

- The runner refuses to start if the seal is missing or any sealed file changed, and refuses to overwrite an existing results/test directory.
- A crashed or partial run is kept with its progress log; a corrected run goes into a new directory with an AMENDMENT-<n>.md that states what changed and why.
- If the reproduction misses its tolerance, the extension is still reported, with the discrepancy stated next to it.
- If any type's audit validity is below 80%, the sensitivity analysis (secondary 4) is reported next to the primary result, not instead of it.

## Validation scope

Planned separate checks: re-score 50 test claims with the upstream `minicheck` Inferencer from cache/src/MiniCheck (pointed at the local model directory) and compare with our scores (absolute difference at most 1e-3); recompute BAcc with scikit-learn's `balanced_accuracy_score`; recompute the primary gap from the score files with an independent script.

## Unrun

- The sealed test run (next stage):
  `cd ../../toolkit && python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py ./results/test-receipt.json.gz -- ./environment/.venv/bin/python ./scripts/run_test.py`
- The blind hand audit of private/audit-sheet.jsonl (50 edits per type), written by the test run before any seeded score is read.
- The full 10-dataset reproduction on LLM-AggreFact (needs Harsh to accept the dataset terms on Hugging Face himself): after accepting, `cd environment && .venv/bin/python -c "from datasets import load_dataset; load_dataset('lytang/LLM-AggreFact', split='test')"`, then score with `src/scorer.py`.
- TofuEval MediaS and MeetB (documents must be rebuilt from MediaSum `news_dialogue.json` and MeetingBank) and ClaimVerify (rebuilt from verifiability judgments). Not in this cohort.
- Code: nothing here tests code; the SOP sentence's code plan is outside this protocol.
