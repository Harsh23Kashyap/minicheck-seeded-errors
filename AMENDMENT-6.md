# AMENDMENT-6: the seeded-minus-natural gap away from the 0.5 threshold, from the kept score files

Written 2026-12-12 in the final round, after the fourth 10-model review, and sealed in results/freeze-amendment-6.json together with scripts/analyse_amendment6.py and the sealed scripts it reuses, before any value below was computed. No model is called and no row is scored. PROTOCOL.md, AMENDMENT-1.md to AMENDMENT-5.md, their seals and every earlier results directory stay as they are; this amendment reads them and writes only results/test-amendment-6/.

## Why

Every gap so far is measured at one operating point, threshold 0.5. At that point MiniCheck-FT5 rejects 11.0% of supported claims on AggreFact-CNN (55 of 502), 20.7% on AggreFact-XSum (59 of 285) and 44.1% on WiCE (49 of 111). Natural recall follows the same order (50.9%, 69.2%, 89.9%), so a gap at 0.5 can reflect where 0.5 sits on each dataset as well as how separable the errors are. The review asked for threshold-free and matched-specificity versions of the gap, the prespecified pooled within-document gap with its interval, and a negation-excluded gap beside the entity-excluded one.

## What was known before the seal

- Every result at threshold 0.5 in FINDINGS.md, including the per-dataset accepted-only gaps of edit seed 0 (points from results/test-amendment-2/analysis.json: AggreFact-CNN +29.2, AggreFact-XSum +4.0, WiCE -14.0), the entity-excluded gaps (AMENDMENT-3) and the per-type seeded recalls with Wilson intervals (AMENDMENT-1). Single-type and negation-excluded gap points at 0.5 were derivable from those counts; no stage computed them or their intervals.
- The pooled within-document gaps of AMENDMENT-5 were already in results/test-amendment-5-analysis/analysis.json (computed by the sealed AMENDMENT-4 code) and were read at this stage before this file was written: seed 0, all system groups, AggreFact-CNN +28.5 (23.8 to 33.3), AggreFact-XSum +7.3 (-10.0 to 24.7). This amendment recomputes them as a check and reports them; it does not choose anything from them.
- No AUROC, threshold sweep or matched-specificity recall of any arm had been computed by any stage (FINDINGS.md Limits: "No threshold sweep or AUROC comparison of the two arms was run").
- A fake-score smoke test checked the new estimators before the seal (private/scratch/a6-smoke/smoke.py, random scores only, no kept score file read): weighted AUROC, matched threshold and recall equal a brute-force loop over expanded resamples (largest difference 2.2e-16, 0, 0).
- A dry run of the whole script on a fake tree (private/scratch/a6-smoke/fake_main.py: the kept rows with every score replaced by a random number) checked that it runs end to end (18 s). Its score-based values are random and say nothing about MiniCheck. Its item 9 counts do not depend on scores and were seen before the seal: of the 290 AggreFact-CNN overlap documents of the not_in_sota_file stratum, 203 also hold a row that is in the SOTA test file; of the 37 on AggreFact-XSum, 1 does. That stratum is a row stratum, not a document-disjoint one.

## What is computed

Part A, the SOTA test files (results/test/base-scores.jsonl and results/test/seeded-scores-s{0..4}.jsonl), per dataset (AggreFact-CNN, AggreFact-XSum, WiCE) and edit seed 0 to 4. Supported claims are the label-1 rows; natural errors the label-0 rows; seeded edits the accepted-only edits of that seed.

1. AUROC of natural errors against supported claims, and of seeded edits against the same supported claims: the probability that a random error scores below a random supported claim, ties counted one half. AUROC gap = seeded AUROC minus natural AUROC. Chance is 0.5 for each AUROC and 0 for the gap.
2. Matched-specificity recall at supported-claim rejection rates q = 0.10 and q = 0.25: the threshold is the k-th lowest supported score with k = floor(q times the number of supported claims), so that k supported claims are rejected; recall is the share of errors scored at or below it; gap = seeded minus natural recall. The realised rejection rate is reported. Chance recall equals q.
3. Macro means over the three datasets of items 1 and 2, and the AggreFact-CNN minus WiCE difference of natural AUROC and of natural recall at q = 0.10.
4. The negation-excluded dataset-level gap at 0.5 per dataset and macro, beside the entity-excluded gap, with the sealed AMENDMENT-3 code path (scripts/analyse_amendment2.Boot, gap_columns, recalls, combined_gap; bootstrap stream equal to the edit seed). The same function rerun with entity swaps excluded must equal results/test-amendment-3/analysis.json exactly; it is the check that the code path is unchanged.
5. Single-type gaps at 0.5 per dataset (seeded recall of one edit type minus natural recall), same code path; a type with fewer than 20 edits in a dataset is descriptive only (PROTOCOL.md floor).

Part B, the AMENDMENT-5 cohort (results/test-amendment-5/, full public release, AggreFact-CNN and AggreFact-XSum, documents with both gold labels).

6. The pooled (claim-weighted) within-document gap, all system groups, seeds 0 to 4, recomputed with the sealed scripts/analyse_amendment3.within_gap and the AMENDMENT-4 resampling key [edit seed, dataset index, 0]; the point and interval must equal the kept analysis.json exactly.
7. The negation-excluded within-document gap (document-weighted and pooled), all system groups, seeds 0 to 4, key [edit seed, dataset index, 0, 2], with its verdict by the AMENDMENT-4 rule against the SOTA negation-excluded dataset-level gap of the same seed (item 4). The entity-excluded values are read from the kept analysis.json beside it.
8. AUROC of natural errors and of seeded edits against supported claims in this cohort (items 1 and 2 estimators, all system groups), per dataset and seed.
9. Document overlap of the not_in_sota_file stratum: how many of its overlap documents (the 290 and 37 of AMENDMENT-5) also hold a row that is in the SOTA test file, and how many cohort documents appear among the clusters of results/test/base-scores.jsonl.

Intervals for items 1 to 3 and 8: 10,000 document-cluster resamples per dataset, numpy default_rng([6, edit seed, dataset index]) for Part A and default_rng([6, 100 + edit seed, dataset index]) for Part B, integers(0, K, K) per resample over the sorted cluster ids of all the dataset's rows and edits, percentile 95% interval. Every arm of a dataset is computed on the same resample, so the gap intervals are paired. The matched-specificity threshold is recomputed inside each resample from the resampled supported claims. Macro values and cross-dataset differences combine resample b of each dataset; no document is in two datasets (checked). Bootstrap draws are called resampling streams, not seeds.

## Reading rule, fixed before the numbers

- Primary of this amendment: edit seed 0, SOTA test files, per-dataset AUROC gap. "Survives away from 0.5 with the same sign" if it has the sign of that dataset's seed-0 gap at 0.5 (+29.2, +4.0, -14.0) and its interval excludes 0; "reverses" if it has the opposite sign and its interval excludes 0; otherwise "interval includes 0". The matched-specificity gaps at q = 0.10 and q = 0.25 are read by the same rule beside it. Stable if seeds 0 to 4 give the same verdict; the five edit seeds are robustness draws on one fixed natural arm, not replications.
- The macro AUROC gap is reported with its interval and read by sign only. AUROC points and recall points are on different scales, so no +10 target applies to the AUROC gap.
- Cross-dataset (FINDINGS.md C32): if the AggreFact-CNN minus WiCE natural AUROC difference, or the natural recall difference at q = 0.10, has the sign of the 0.5 difference (-39.0 points) with an interval that excludes 0, "natural recall moves across datasets" holds at matched specificity for that measure; otherwise it is not shown apart from the operating point.
- The seeded arm is built only from claims the checker scored above 0.5, so it still depends on the threshold through source selection. AUROC and matched specificity remove the operating point from the comparison of scores, not from the construction of the seeded pool; FINDINGS.md must say so beside any reading.
- The negation-excluded gaps (items 4 and 7) were asked for after the 0.5 results were known; they are sensitivity analyses reported beside the entity-excluded ones, never as a new primary.
- Part B is not the SOTA population (it mixes older summarizers with SOTA ones), so its AUROC values are read beside Part A, not as a replication; differences between the two parts are descriptive with no interval.
- None of this replaces the sealed primary (+6.36, 0.58 to 12.07) or any earlier amendment's result.

## Commands

Analysis (light, CPU only, run directly):
`cd . && environment/.venv/bin/python scripts/receipt.py results/test-amendment-6-receipt.json.gz -- environment/.venv/bin/python scripts/analyse_amendment6.py > results/logs/amendment-6-analyse.log 2>&1`

## Failure handling

The script checks all seven seals and refuses to overwrite results/test-amendment-6/analysis.json. If a check in items 4 or 6 does not match, the analysis still writes its values and reports the mismatch beside them. A crashed run keeps its progress file and receipt; a correction gets AMENDMENT-7.md and a new folder.
