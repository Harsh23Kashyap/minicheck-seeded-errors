# Claims

Every sentence and number that may appear on the site or in the email. The text is exact; the site and the email quote it or a shorter form whose numbers are all listed here. `python3 validate/check_claims.py` re-reads each display value from its evidence pointer and fails on any mismatch (352 checks over 44 claims passed on 12 Dec 2026, final round). Differences and rates that no earlier file held are in results/findings-derived.json and results/findings-derived-amendment-5.json, written by scripts/findings_derived.py and scripts/findings_derived_a5.py from the kept result files.

Reading rules that go with these claims:

- C2 (the three per-dataset gaps) comes first, with C38 (the AUROC gaps away from 0.5) beside it, before C4 or C5. C32 (at 0.5 seeded recall spans 6.8 points across datasets, natural recall 39.0) is never quoted without C40: at matched specificity the natural-recall difference between AggreFact-CNN and WiCE has an interval that includes 0, so C32 is an operating-point statement. The macro gap averages gaps of opposite sign and its interval holds no between-dataset variance, so it describes these three datasets only.
- C27 is never quoted without its decomposition (39.0 of the 43.2 points are natural recall) and the pool asymmetry (11.0% against 44.1% of supported claims rejected). C27 and C28 are post-hoc sensitivity analyses (AMENDMENT-3 was written after the per-dataset gaps were seen).
- C17 is a source-pool sensitivity analysis, not a bound: edits of rejected claims are not caught by construction (C18, below 100%). By the sealed AMENDMENT-2 rule the AggreFact-CNN gap is not explained by conditioning on acceptance and for WiCE selection is not excluded. C18 goes beside every unfiltered number (C17, C19, C21).
- The WiCE gap of -14.0 is never quoted without C17 (not established once rejected-source edits are added) and C28 (its interval includes 0 without entity swaps). C28 reports a change in which intervals exclude 0; never write that a gap "depends on" entity swaps.
- C25 and C26: the gaps compare seeded and natural errors on the same datasets, never "the same documents". The within-document gap is below the sealed floor on every dataset, is quoted only as descriptive, and moves away from the dataset-level gaps, so inside the SOTA subset those gaps are not confound-controlled. The within-document test on the full release is C33 to C35.
- C7 and C27: the five edit seeds are robustness draws on one fixed natural arm, never replications.
- C8 is an oracle-assisted diagnostic (it uses the gold labels). C21 is an observable counting rule with an oracle-clean seed pool; it is not label-free, because its seeds come from gold-supported claims.
- C11 (+15.9 without entity swaps) is exploratory, is never quoted without C4 and C20 beside it, always gives the Wilson interval that includes the 80% floor, and always says that AI models, not a person, marked the audit. The edits are candidate seeded errors. C28's macro equals the same +15.9.
- C24 and C30: a second implementation importing no producer code, written by the same workflow; never "independent".
- C31: the three test sets are model-written summaries and human-written Wikipedia claims; no sentence calls them LLM output.
- C13 is one pair of runs on one laptop; it says nothing about variation across machines. C17 to C24 are labelled clean rerun because results/rerun-amendment-2.json reports matched, and C25 to C30 because results/rerun-amendment-3.json reports matched.
- C12's expected gap of 0 for a random checker follows from its definition; it is a baseline, not evidence.
- No AMENDMENT-4 number appears here: its run stopped unfinished. C33 to C37 come from AMENDMENT-5, which ran the AMENDMENT-4 design unchanged into a new folder.
- C33 leads the within-document result and is never quoted without C35 (the cohort mixes older and SOTA summarizers, so the comparison with +29.2 and +4.0 is descriptive, and AggreFact-XSum has no verdict). Say "same documents of the full public release", never "the SOTA test set". C34's AggreFact-XSum seed-4 interval excludes 0, so its verdict is not stable; never call AggreFact-XSum a reversal or a match.
- C33 to C37 are labelled separately implemented local validation, not clean rerun: the clean rerun of the AMENDMENT-5 analysis matched (results/rerun-amendment-5.json, matched true, byte-identical), but it reran the analysis, not the scoring, and seeds 2 to 4 were scored once.
- C34 and C43: the 290 and 37 documents contribute rows absent from the SOTA test file; 203 of the 290 also hold SOTA-file rows. Say "previously unscored rows", never "held-out" or "documents never scored before". C35 is scoped to the full-release cohort and to the document; it does not control summarizer, source selection or edit type.
- C38 to C44 come from AMENDMENT-6 (no model call, kept score files). C38 and C39 are always quoted with the caveat that the seeded pool is built from claims scored above 0.5, and with chance (0 for the AUROC gap, 10% recall at the matched threshold). C41 is a post-hoc sensitivity analysis, reported beside C28, never as a new primary. They are labelled separately implemented local validation until the AMENDMENT-6 clean rerun reports matched. The edits are candidate seeded errors throughout.

## C1

Rerunning the released MiniCheck-FT5 checkpoint at threshold 0.5 gave balanced accuracy 69.96 on AggreFact-CNN, 74.26 on AggreFact-XSum and 72.87 on WiCE, against 69.9, 74.3 and 72.2 in Table 2 of the paper (mean 72.36 against 72.1, the mean of those three Table 2 cells, derived here).

- Label: fresh reproduced
- Evidence: `PROTOCOL.md`, `results/test-amendment-1/reproduction.json#/AggreFact-CNN/ours`, `results/test-amendment-1/reproduction.json#/AggreFact-XSum/ours`, `results/test-amendment-1/reproduction.json#/WiCE/ours`, `results/test-amendment-1/reproduction.json#/AggreFact-CNN/reported`, `results/test-amendment-1/reproduction.json#/AggreFact-XSum/reported`, `results/test-amendment-1/reproduction.json#/WiCE/reported`, `results/test-amendment-1/reproduction.json#/mean/ours`, `results/test-amendment-1/reproduction.json#/mean/reported`, `results/crosscheck-validation.json#/recomputed/scikit_learn`, `results/rerun.json#/matched`
- Display values: 0.5, 69.96, 74.26, 72.87, 69.9, 74.3, 72.2, 72.36, 72.1

## C2

Seeded errors were caught 29.2 points more often than natural errors on AggreFact-CNN (95% interval 16.1 to 42.7; 57 natural errors), 4.0 points more often on AggreFact-XSum (-3.1 to 11.0; 273) and 14.0 points less often on WiCE (-23.1 to -5.6; 247).

- Label: separately implemented local validation
- Evidence: `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/gap`, `PROTOCOL.md`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/gap_ci95/0`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/gap_ci95/1`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/natural_n`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-XSum/gap`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-XSum/gap_ci95/0`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-XSum/gap_ci95/1`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-XSum/natural_n`, `results/extension-validation.json#/recomputed/per_dataset/WiCE/gap`, `results/extension-validation.json#/recomputed/per_dataset/WiCE/gap_ci95/0`, `results/extension-validation.json#/recomputed/per_dataset/WiCE/gap_ci95/1`, `results/extension-validation.json#/recomputed/per_dataset/WiCE/natural_n`
- Display values: 29.2, 95, 16.1, 42.7, 57, 4.0, -3.1, 11.0, 273, 14.0, -23.1, -5.6, 247

## C3

The checker rejected 29 of 57 natural errors (50.9%) on AggreFact-CNN, 189 of 273 (69.2%) on AggreFact-XSum and 222 of 247 (89.9%) on WiCE, and 918 of 1,147 seeded errors (80.0%), 314 of 429 (73.2%) and 91 of 120 (75.8%).

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/natural_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-XSum/natural_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-XSum/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/natural_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/seeded_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/seeded_n`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-XSum/seeded_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-XSum/seeded_n`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/seeded_recall`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/seeded_n`
- Display values: 29, 50.9, 189, 69.2, 222, 89.9, 918, 1,147, 80.0, 314, 429, 73.2, 91, 120, 75.8, 57, 273, 247

## C4

Averaged over the three datasets, the seeded-minus-natural gap is +6.36 points (95% document-cluster interval 0.58 to 12.07, 10,000 resamples). It averages gaps of opposite sign and holds no between-dataset variance, so the per-dataset gaps are the result to read. The point estimate is below the +10 points the sealed hypothesis predicted and the interval does not exclude +10; the sealed decision rule labels a gap between 0 and +10 whose interval excludes 0 a smaller effect in that direction.

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/primary_gap`, `PROTOCOL.md`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap_ci95/1`, `results/audit-sensitivity.json#/n_boot`, `results/extension-validation.json#/recomputed/decision`, `results/rerun.json#/primary_gap_abs_diff_max`
- Display values: +6.36, 95, 0.58, 12.07, 10,000, +10

## C5

In short: seeded errors were caught 29.2 points more often than natural ones on AggreFact-CNN and 14.0 points less often on WiCE; averaging these opposite-sign gaps gives 6.4 points (0.6 to 12.1), below the predicted 10 without excluding it.

- Label: clean rerun
- Evidence: `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/gap`, `results/extension-validation.json#/recomputed/per_dataset/WiCE/gap`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap_ci95/1`, `PROTOCOL.md`
- Display values: 29.2, 14.0, 6.4, 0.6, 12.1, 10

## C6

Weighted by each dataset's natural error count instead, the gap is -1.26 points (-6.66 to 3.91), which is inconclusive.

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/gap_natural`, `results/test-amendment-1/summary.json#/seeds/0/gap_natural_ci95/0`, `results/test-amendment-1/summary.json#/seeds/0/gap_natural_ci95/1`
- Display values: -1.26, -6.66, 3.91

## C7

Across five edit seeds the macro gap ranged from 6.36 to 8.03 points, and every one of the five intervals excluded 0; the seeds are robustness draws of the edits on one fixed natural arm, not replications.

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seed_spread/min`, `results/test-amendment-1/summary.json#/seed_spread/max`, `results/test-amendment-1/summary.json#/seeds/0/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/1/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/2/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/3/primary_gap_ci95/0`, `results/test-amendment-1/summary.json#/seeds/4/primary_gap_ci95/0`
- Display values: 6.36, 8.03, 0

## C8

The checker accepted 137 of the 577 natural errors. The oracle-assisted error-seeding diagnostic, which needs the gold labels, estimated 147 missed errors (ratio to the truth 1.07, 95% interval 0.80 to 1.46), but per dataset it gave 7 against 28 on AggreFact-CNN (ratio 0.26, 0.15 to 0.44) and 71 against 25 on WiCE (2.83, 1.57 to 5.38), so the total is close only because errors in opposite directions cancel.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/misses/true`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-XSum/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/n_unsupported`, `results/test-amendment-1/summary.json#/seeds/0/misses/mills`, `results/test-amendment-1/summary.json#/seeds/0/misses/mills_ratio`, `PROTOCOL.md`, `results/test-amendment-1/summary.json#/seeds/0/misses/mills_ratio_ci95/0`, `results/test-amendment-1/summary.json#/seeds/0/misses/mills_ratio_ci95/1`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/mills_estimated_misses`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/true_misses`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/mills_estimated_misses`, `results/test-amendment-1/summary.json#/seeds/0/datasets/WiCE/true_misses`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/AggreFact-CNN/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/AggreFact-CNN/ratio_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/AggreFact-CNN/ratio_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/WiCE/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/WiCE/ratio_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/misses/oracle_assisted_accepted/WiCE/ratio_ci95/1`
- Display values: 137, 577, 147, 1.07, 95, 0.80, 1.46, 7, 28, 71, 25, 0.26, 0.15, 0.44, 2.83, 1.57, 5.38

## C9

The checker's own probabilities, used as a calibration-based control, estimated 78 missed errors (ratio 0.57, 0.49 to 0.68).

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/misses/probability`, `results/test-amendment-1/summary.json#/seeds/0/misses/probability_ratio`, `results/test-amendment-1/summary.json#/seeds/0/misses/probability_ratio_ci95/0`, `results/test-amendment-1/summary.json#/seeds/0/misses/probability_ratio_ci95/1`
- Display values: 78, 0.57, 0.49, 0.68

## C10

By edit type, the checker caught 92.1% of negations, 86.5% of date shifts, 82.0% of number changes and 59.3% of entity swaps (Wilson intervals that treat claims as independent).

- Label: clean rerun
- Evidence: `results/test-amendment-1/summary.json#/seeds/0/types/negation/recall`, `results/test-amendment-1/summary.json#/seeds/0/types/date/recall`, `results/test-amendment-1/summary.json#/seeds/0/types/number/recall`, `results/test-amendment-1/summary.json#/seeds/0/types/entity/recall`
- Display values: 92.1, 86.5, 82.0, 59.3

## C11

An AI agent (Claude) marking 200 edits blind to the checker's scores, in place of the human reader the protocol specified, judged 39 of 50 entity swaps to be real errors (78%, Wilson 65% to 87%, an interval that includes the 80% floor); without entity swaps the gap is +15.9 points (9.9 to 21.7), an exploratory figure. No person has checked these marks.

- Label: actual local execution
- Evidence: `results/audit-sensitivity.json#/validity/number/n`, `results/audit-sensitivity.json#/validity/date/n`, `results/audit-sensitivity.json#/validity/entity/n`, `results/audit-sensitivity.json#/validity/negation/n`, `results/audit-sensitivity.json#/validity/entity/valid`, `results/audit-sensitivity.json#/validity/entity/share`, `results/audit-sensitivity.json#/validity/entity/wilson95/0`, `results/audit-sensitivity.json#/validity/entity/wilson95/1`, `PROTOCOL.md`, `results/audit-sensitivity.json#/gap_macro_without_dropped`, `results/audit-sensitivity.json#/gap_macro_without_dropped_ci95/0`, `results/audit-sensitivity.json#/gap_macro_without_dropped_ci95/1`, `results/crosscheck-validation.json#/recomputed/entity_free_seed0`, `AMENDMENT-2.md`
- Display values: 200, 39, 50, 78%, 65%, 87%, 80%, +15.9, 9.9, 21.7

## C12

A checker that rejects claims at random has an expected gap of 0; MiniCheck-FT5 rejected 11.0%, 20.7% and 44.1% of supported claims on AggreFact-CNN, AggreFact-XSum and WiCE, and every natural and seeded recall is higher than its dataset's rate.

- Label: separately implemented local validation
- Evidence: `results/crosscheck-validation.json`, `results/crosscheck-validation.json#/recomputed/scikit_learn/AggreFact-CNN/supported_rejection_rate`, `results/crosscheck-validation.json#/recomputed/scikit_learn/AggreFact-XSum/supported_rejection_rate`, `results/crosscheck-validation.json#/recomputed/scikit_learn/WiCE/supported_rejection_rate`
- Display values: 0, 11.0, 20.7, 44.1

## C13

A clean rerun in a fresh environment reproduced all 9,955 scores with a largest difference of 0.0 and the same gap; this is one pair of runs on one laptop.

- Label: clean rerun
- Evidence: `results/rerun.json#/score_stats/base-scores.jsonl/rows`, `results/rerun.json#/score_stats/seeded-scores-s0.jsonl/rows`, `results/rerun.json#/score_stats/seeded-scores-s1.jsonl/rows`, `results/rerun.json#/score_stats/seeded-scores-s2.jsonl/rows`, `results/rerun.json#/score_stats/seeded-scores-s3.jsonl/rows`, `results/rerun.json#/score_stats/seeded-scores-s4.jsonl/rows`, `results/rerun.json#/score_stats/base-scores.jsonl/max_abs_score_diff`, `results/rerun.json#/matched`, `results/rerun.json#/primary_gap_abs_diff_max`
- Display values: 9,955, 0.0

## C14

The released MiniCheck code matched our scorer within 4.4e-6 on 170 scorings, with every decision equal.

- Label: separately implemented local validation
- Evidence: `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/seeded-near@mps/max_abs_diff`, `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/base-random@mps/n`, `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/seeded-random@mps/n`, `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/base-near@mps/n`, `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/seeded-near@mps/n`, `results/crosscheck-validation.json#/recomputed/upstream_crosscheck/by_sample/base-random@cpu/n`
- Display values: 4.4e-6, 170

## C15

Seeded errors were built only from supported claims the checker had accepted (62 of 111 on WiCE), while natural errors were not filtered, so part of each gap may come from that selection.

- Label: actual local execution
- Evidence: `results/crosscheck-validation.json#/recomputed/scikit_learn/WiCE/confusion/tp`, `results/crosscheck-validation.json#/recomputed/scikit_learn/WiCE/confusion/fn`
- Display values: 62, 111

## C16

The paper's 10-dataset average of 74.7 was not reproduced: the LLM-AggreFact release is gated behind a terms click-through that we did not accept, so only three datasets rebuilt from their public originals were used (AggreFact-CNN has 559 test claims here against 558 in the paper).

- Label: unrun
- Evidence: `BASELINE_FIDELITY.md`, `results/test-amendment-1/summary.json#/seeds/0/datasets/AggreFact-CNN/n`, `PROTOCOL.md`
- Display values: 10, 74.7, 559, 558

## C17

Seeding the 163 supported claims the checker had rejected as well (55, 59 and 49 per dataset), the unfiltered gap is +31.1 points on AggreFact-CNN (18.0 to 44.3), +7.9 on AggreFact-XSum (1.1 to 14.6) and -4.2 on WiCE (-10.2 to 1.6). By the sealed AMENDMENT-2 rule the AggreFact-CNN gap is not explained by conditioning on acceptance, while for WiCE selection is not excluded and a negative gap is not established; the unfiltered arm is a source-pool sensitivity analysis, not a bound.

- Label: clean rerun
- Evidence: `results/crosscheck-validation.json#/recomputed/scikit_learn/AggreFact-CNN/confusion/fn`, `results/crosscheck-validation.json#/recomputed/scikit_learn/AggreFact-XSum/confusion/fn`, `results/crosscheck-validation.json#/recomputed/scikit_learn/WiCE/confusion/fn`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-CNN/unfiltered_gap`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-CNN/unfiltered_gap_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-CNN/unfiltered_gap_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-XSum/unfiltered_gap`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-XSum/unfiltered_gap_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-XSum/unfiltered_gap_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/WiCE/unfiltered_gap`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/WiCE/unfiltered_gap_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/WiCE/unfiltered_gap_ci95/1`, `results/amendment-2-validation.json#/passed`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`, `AMENDMENT-2.md`
- Display values: 163, 55, 59, 49, +31.1, 18.0, 44.3, +7.9, 1.1, 14.6, -4.2, -10.2, 1.6

## C18

Edits of the rejected claims were caught 97.9%, 91.5% and 95.7% of the time (141, 117 and 117 edits). These rates are below 100%, so some of those edits crossed back above 0.5 and adding them does not raise seeded recall by construction; on these data it raised it on every dataset.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-CNN/rejected_seeded_recall`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-XSum/rejected_seeded_recall`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/WiCE/rejected_seeded_recall`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-CNN/rejected_seeded_n`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/WiCE/rejected_seeded_n`, `results/test-amendment-2/analysis.json#/seeds/0/per_dataset/AggreFact-XSum/rejected_seeded_n`, `results/test-amendment-2/analysis.json#/threshold`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 97.9%, 91.5%, 95.7%, 141, 117, 0.5

## C19

Unfiltered, the average gap is +11.6 points (6.3 to 17.0) and the natural-count-weighted gap is +5.0 (0.6 to 9.3); both are secondary results.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_macro`, `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_macro_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_macro_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_natural`, `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_natural_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/combined/unfiltered_natural_ci95/1`, `results/amendment-2-validation.json#/passed`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: +11.6, 6.3, 17.0, +5.0, 0.6, 9.3

## C20

A score-blind local judge (qwen2.5:7b) agreed with the earlier AI marks on 192 of 200 edits (Cohen's kappa 0.62, 0.32 to 0.83) and judged 42 of 50 entity swaps valid (84%), so under its marks no edit type falls below the floor and the gap stays +6.36.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/judge/agree`, `results/test-amendment-2/analysis.json#/judge/n_compared`, `results/test-amendment-2/analysis.json#/judge/kappa`, `results/test-amendment-2/analysis.json#/judge/kappa_ci95_edit_resampling/0`, `results/test-amendment-2/analysis.json#/judge/kappa_ci95_edit_resampling/1`, `results/test-amendment-2/analysis.json#/judge/by_type/entity/judge_valid`, `results/test-amendment-2/analysis.json#/judge/by_type/entity/n`, `results/test-amendment-2/analysis.json#/judge/by_type/entity/judge_share`, `results/test-amendment-2/analysis.json#/judge/gap_macro_without_judge_dropped`, `results/amendment-2-validation.json#/recomputed/judge_agree`, `results/amendment-2-validation.json#/recomputed/kappa`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 192, 200, 0.62, 0.32, 0.83, 42, 50, 84%, +6.36

## C21

An observable counting rule, which needs no labels on the checked claims but draws its seeds from gold-supported claims (an oracle-clean seed pool), gave 198 missed errors with accepted-only seeded recall (ratio 1.45, 1.10 to 1.94) and 137 with unfiltered seeded recall (1.00, 0.79 to 1.29), whose per-dataset ratios of 0.66, 0.88 and 1.82 again cancel.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_accepted/total/estimated`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_accepted/total/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_accepted/total/ratio_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_accepted/total/ratio_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/total/estimated`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/total/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/total/ratio_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/total/ratio_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/AggreFact-CNN/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/AggreFact-XSum/ratio`, `results/test-amendment-2/analysis.json#/seeds/0/misses/observable_unfiltered/WiCE/ratio`, `results/amendment-2-validation.json#/passed`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 198, 1.45, 1.10, 1.94, 137, 1.00, 0.79, 1.29, 0.66, 0.88, 1.82

## C22

On WiCE the checker caught 191 of 215 partially supported claims and 31 of 32 not supported ones, with accepted-only gaps of -13.0 (-22.3 to -4.4) and -21.0 (-30.7 to -10.7), so the partial-support labels do not explain the negative WiCE gap.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/partially_supported/caught`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/partially_supported/n`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/not_supported/caught`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/not_supported/n`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/partially_supported/accepted_gap`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/partially_supported/accepted_gap_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/partially_supported/accepted_gap_ci95/1`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/not_supported/accepted_gap`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/not_supported/accepted_gap_ci95/0`, `results/test-amendment-2/analysis.json#/seeds/0/wice_by_natural_label/not_supported/accepted_gap_ci95/1`, `results/amendment-2-validation.json#/passed`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 191, 215, 31, 32, -13.0, -22.3, -4.4, -21.0, -30.7, -10.7

## C23

Our 559 AggreFact-CNN test rows hold 558 distinct document and summary pairs (one duplicated pair), and leaving any one row out keeps balanced accuracy between 69.52 and 70.41.

- Label: clean rerun
- Evidence: `results/test-amendment-2/analysis.json#/cnn_row_count/rows`, `results/test-amendment-2/analysis.json#/cnn_row_count/distinct_doc_summary_pairs`, `results/test-amendment-2/analysis.json#/cnn_row_count/bacc_leave_one_out_min`, `results/test-amendment-2/analysis.json#/cnn_row_count/bacc_leave_one_out_max`, `results/amendment-2-validation.json#/passed`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 559, 558, 69.52, 70.41

## C24

A second implementation of the AMENDMENT-2 analysis, written from the amendment text and the raw score files and importing no producer code (the same workflow wrote both), passed 489 of 489 checks and rejected 7 of 7 planted corruptions.

- Label: clean rerun
- Evidence: `results/amendment-2-validation.json#/n_checks`, `results/amendment-2-validation.json#/corruption_tests/0/rejected`, `results/amendment-2-validation.json#/corruption_tests/1/rejected`, `results/amendment-2-validation.json#/corruption_tests/2/rejected`, `results/amendment-2-validation.json#/corruption_tests/3/rejected`, `results/amendment-2-validation.json#/corruption_tests/4/rejected`, `results/amendment-2-validation.json#/corruption_tests/5/rejected`, `results/amendment-2-validation.json#/corruption_tests/6/rejected`, `results/rerun-amendment-2.json#/matched`, `results/rerun-amendment-2-validation.json#/passed`
- Display values: 489, 7

## C25

Natural errors and seeded edits are different rows: 13 of 384 AggreFact-CNN documents, 15 of 483 AggreFact-XSum documents and 1 of 355 WiCE documents hold both a natural error and an edit of an accepted claim, so the gaps compare the two kinds of error on the same datasets, not on the same documents.

- Label: clean rerun
- Evidence: `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/AggreFact-CNN/documents_with_both_natural_and_accepted_edit`, `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/AggreFact-CNN/documents`, `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/AggreFact-XSum/documents_with_both_natural_and_accepted_edit`, `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/AggreFact-XSum/documents`, `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/WiCE/documents_with_both_natural_and_accepted_edit`, `results/test-amendment-3/analysis.json#/seeds/0/overlap_counts/WiCE/documents`, `results/amendment-3-validation.json#/passed`, `results/rerun-amendment-3.json#/matched`
- Display values: 13, 384, 15, 483, 1, 355

## C26

Within those documents every dataset falls below the sealed floor of 20 documents, 30 natural errors and 30 edits, so the within-document gap is descriptive only: +12.8 points on AggreFact-CNN (-13.5 to 40.4; 13 natural errors, 36 edits) and +22.2 on AggreFact-XSum (-4.4 to 50.0; 15 natural errors, 22 edits), with WiCE on one document. Both move away from the dataset-level gaps (+29.2 and +4.0), so those gaps are not confound-controlled.

- Label: clean rerun
- Evidence: `results/test-amendment-3/analysis.json#/floor/documents`, `results/test-amendment-3/analysis.json#/floor/natural_errors`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-CNN/accepted/gap_doc_weighted`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-CNN/accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-CNN/accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-CNN/accepted/seeded_edits`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-XSum/accepted/gap_doc_weighted`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-XSum/accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-XSum/accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-XSum/accepted/seeded_edits`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-CNN/accepted/natural_errors`, `results/test-amendment-3/analysis.json#/seeds/0/within_document/AggreFact-XSum/accepted/natural_errors`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-CNN/gap`, `results/extension-validation.json#/recomputed/per_dataset/AggreFact-XSum/gap`, `results/amendment-3-validation.json#/passed`, `results/rerun-amendment-3.json#/matched`
- Display values: 20, 30, +12.8, -13.5, 40.4, 36, +22.2, -4.4, 50.0, 22, 13, 15, +29.2, +4.0

## C27

The AggreFact-CNN gap exceeds the WiCE gap by 43.2 points (95% interval 27.7 to 59.2, accepted-only, edit seed 0; 46.1, 30.2 to 62.3, without entity swaps), a post-hoc sensitivity analysis. Of the 43.2 points, 39.0 are natural recall and 4.2 are seeded recall, and the seeding pools were filtered differently (11.0% of supported claims rejected on AggreFact-CNN, 44.1% on WiCE). The interval excludes 0 on all five edit seeds (lowest lower end 24.7), which are robustness draws on one fixed natural arm.

- Label: clean rerun
- Evidence: `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted/point`, `PROTOCOL.md`, `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted/ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted/ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted_entity_excluded/point`, `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted_entity_excluded/ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/cnn_minus_wice/dataset_level_accepted_entity_excluded/ci95/1`, `results/test-amendment-3/analysis.json#/seeds/1/cnn_minus_wice/dataset_level_accepted/ci95/0`, `results/test-amendment-3/analysis.json#/seeds/2/cnn_minus_wice/dataset_level_accepted/ci95/0`, `results/test-amendment-3/analysis.json#/seeds/3/cnn_minus_wice/dataset_level_accepted/ci95/0`, `results/test-amendment-3/analysis.json#/seeds/4/cnn_minus_wice/dataset_level_accepted/ci95/0`, `results/findings-derived.json#/cnn_minus_wice/natural_recall_part`, `results/findings-derived.json#/cnn_minus_wice/seeded_recall_part`, `results/findings-derived.json#/per_dataset/AggreFact-CNN/supported_rejection_rate`, `results/findings-derived.json#/per_dataset/WiCE/supported_rejection_rate`, `results/amendment-3-validation.json#/passed`, `results/rerun-amendment-3.json#/matched`
- Display values: 43.2, 95, 27.7, 59.2, 46.1, 30.2, 62.3, 0, 24.7, 39.0, 4.2, 11.0%, 44.1%

## C28

Without entity swaps, a post-hoc sensitivity analysis, the accepted-only gaps are +38.3 points on AggreFact-CNN (25.4 to 51.6; 764 of 1,147 edits), +17.2 on AggreFact-XSum (9.9 to 24.5; 265 of 429) and -7.8 on WiCE (-17.4 to 1.2; 78 of 120): AggreFact-CNN is positive either way, the WiCE interval now includes 0 and the AggreFact-XSum interval now excludes it. No paired interval on the change was computed.

- Label: clean rerun
- Evidence: `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-CNN/gap`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-CNN/gap_ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-CNN/gap_ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-CNN/seeded_n`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/all_types/AggreFact-CNN/seeded_n`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-XSum/gap`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-XSum/gap_ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-XSum/gap_ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/AggreFact-XSum/seeded_n`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/all_types/AggreFact-XSum/seeded_n`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/WiCE/gap`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/WiCE/gap_ci95/0`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/WiCE/gap_ci95/1`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/entity_excluded/WiCE/seeded_n`, `results/test-amendment-3/analysis.json#/seeds/0/dataset_level/all_types/WiCE/seeded_n`, `results/amendment-3-validation.json#/passed`, `results/rerun-amendment-3.json#/matched`
- Display values: +38.3, 25.4, 51.6, 764, 1,147, +17.2, 9.9, 24.5, 265, 429, -7.8, -17.4, 1.2, 78, 120

## C29

The local judge saw a document cut at 18,000 characters for 1 of its 200 edits (0.5%, Wilson 0.09% to 2.8%), a WiCE edit, and 0 of its 200 replies failed to parse.

- Label: clean rerun
- Evidence: `AMENDMENT-3.md`, `results/test-amendment-3/analysis.json#/judge_truncation/doc_truncated`, `results/test-amendment-3/analysis.json#/judge_truncation/n_judged`, `results/test-amendment-3/analysis.json#/judge_truncation/truncation_rate`, `results/test-amendment-3/analysis.json#/judge_truncation/truncation_wilson95/0`, `results/test-amendment-3/analysis.json#/judge_truncation/truncation_wilson95/1`, `results/test-amendment-3/analysis.json#/judge_truncation/parse_failures`, `results/amendment-3-validation.json#/passed`, `results/rerun-amendment-3.json#/matched`
- Display values: 18,000, 1, 200, 0.5%, 0.09%, 2.8%, 0

## C30

A second implementation of the AMENDMENT-3 analysis, importing no producer code (the same workflow wrote both), passed 1,159 of 1,159 checks and rejected 7 of 7 planted corruptions, and a clean rerun in a fresh environment wrote a byte-identical analysis file.

- Label: clean rerun
- Evidence: `results/amendment-3-validation.json#/n_checks`, `results/amendment-3-validation.json#/corruption_tests/0/rejected`, `results/amendment-3-validation.json#/corruption_tests/1/rejected`, `results/amendment-3-validation.json#/corruption_tests/2/rejected`, `results/amendment-3-validation.json#/corruption_tests/3/rejected`, `results/amendment-3-validation.json#/corruption_tests/4/rejected`, `results/amendment-3-validation.json#/corruption_tests/5/rejected`, `results/amendment-3-validation.json#/corruption_tests/6/rejected`, `results/amendment-3-validation.json#/imports_producer`, `results/rerun-amendment-3.json#/byte_identical`, `results/rerun-amendment-3.json#/matched`
- Display values: 1,159, 7

## C31

None of the three test sets is LLM output: the paper describes the AggreFact SOTA claims as summaries from fine-tuned summarizers and WiCE as naturally occurring claims from Wikipedia with their cited documents.

- Label: actual local execution
- Evidence: `SOURCES.md`, `FINDINGS.md`
- Display values: none

## C32

At threshold 0.5, across the three datasets seeded recall spans 6.8 points (73.2% to 80.0%) while natural recall spans 39.0 points (50.9% to 89.9%) (descriptive; the spans have no interval of their own). The checker also rejects 11.0% of supported claims on AggreFact-CNN against 44.1% on WiCE at that threshold, so this spread is not separated from the operating point (C40).

- Label: actual local execution
- Evidence: `results/findings-derived.json#/range_over_datasets/seeded_recall_span`, `results/findings-derived.json#/range_over_datasets/seeded_recall_min`, `results/findings-derived.json#/range_over_datasets/seeded_recall_max`, `results/findings-derived.json#/range_over_datasets/natural_recall_span`, `results/findings-derived.json#/range_over_datasets/natural_recall_min`, `results/findings-derived.json#/range_over_datasets/natural_recall_max`, `scripts/findings_derived.py`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/at_threshold_0.5/supported_rejection_rate`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/at_threshold_0.5/supported_rejection_rate`
- Display values: 6.8, 73.2%, 80.0%, 39.0, 50.9%, 89.9%, 11.0%, 44.1%

## C33

When natural errors and seeded edits come from the same documents of the full public AggreFact release (all system groups, edit seed 0), seeded errors were caught 24.7 points more often than natural ones on AggreFact-CNN (95% interval 19.7 to 29.7; 310 documents, 550 natural errors, 2,555 edits), holding the sign of the +29.2 dataset-level gap, and 12.2 points more often on AggreFact-XSum (-3.8 to 28.5; 52 documents, 85 natural errors, 92 edits), an interval that includes 0 against +4.0.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/gap_doc_weighted`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/overlap_documents`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/natural_errors`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/seeded_edits`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/reference_sota_dataset_level_gap`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/gap_doc_weighted`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/overlap_documents`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/natural_errors`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/seeded_edits`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/reference_sota_dataset_level_gap`, `PROTOCOL.md`, `results/test-amendment-5-analysis/analysis.json`, `results/amendment-5-validation.json#/recomputed/primary_seed0/AggreFact-CNN/all_groups|accepted/gap_doc_weighted`, `results/amendment-5-validation.json#/recomputed/primary_seed0/AggreFact-XSum/all_groups|accepted/gap_doc_weighted`, `results/amendment-5-validation.json#/passed`, `AMENDMENT-5.md`, `AMENDMENT-4.md`, `results/rerun-amendment-5.json#/matched`
- Display values: 24.7, 95, 19.7, 29.7, 310, 550, 2,555, +29.2, 12.2, -3.8, 28.5, 52, 85, 92, 0, +4.0

## C34

On the 290 AggreFact-CNN documents that contribute rows absent from the SOTA test file (previously unscored rows; 203 of these documents also hold SOTA-file rows), the within-document gap is +26.0 points (20.7 to 31.3), and the AggreFact-CNN verdict is the same on all five edit seeds (+24.7 to +26.1); AggreFact-XSum's interval includes 0 on four of the five seeds, and its 37 documents with such rows give +8.1 (-11.7 to 27.0).

- Label: separately implemented local validation
- Evidence: `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/not_in_sota_file|accepted/overlap_documents`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/not_in_sota_file|accepted/gap_doc_weighted`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/not_in_sota_file|accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/not_in_sota_file|accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-5-analysis/analysis.json#/seed_stability/AggreFact-CNN|all_groups|accepted/gap_min`, `results/test-amendment-5-analysis/analysis.json#/seed_stability/AggreFact-CNN|all_groups|accepted/gap_max`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/not_in_sota_file|accepted/overlap_documents`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/not_in_sota_file|accepted/gap_doc_weighted`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/not_in_sota_file|accepted/gap_doc_weighted_ci95/0`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/not_in_sota_file|accepted/gap_doc_weighted_ci95/1`, `results/test-amendment-5-analysis/analysis.json`, `results/test-amendment-5-analysis/analysis.json#/seed_stability/AggreFact-CNN|all_groups|accepted/same_verdict_all_seeds`, `results/test-amendment-5-analysis/analysis.json#/seed_stability/AggreFact-XSum|all_groups|accepted/verdicts`, `results/amendment-5-validation.json#/passed`, `results/test-amendment-6/analysis.json#/part_b_document_overlap_seed0/AggreFact-CNN/of_which_hold_a_row_in_the_sota_test_file`, `results/rerun-amendment-5.json#/matched`
- Display values: 290, +26.0, 20.7, 31.3, +24.7, +26.1, 0, 37, +8.1, -11.7, 27.0, 203

## C35

On the full-release cohort the same-documents objection is answered for AggreFact-CNN, for the document only (not for summarizer, source selection or edit type), and not for AggreFact-XSum; WiCE has no within-document test. The full release mixes older summarizers with SOTA ones, so the within-document gaps are compared with the SOTA dataset-level gaps descriptively only: 4.5 points below on AggreFact-CNN and 8.2 above on AggreFact-XSum, with no interval on either difference.

- Label: separately implemented local validation
- Evidence: `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-CNN/within_minus_sota_dataset_gap`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-XSum/within_minus_sota_dataset_gap`, `AMENDMENT-4.md`, `scripts/findings_derived_a5.py`, `FINDINGS.md`, `results/rerun-amendment-5.json#/matched`
- Display values: 4.5, 8.2

## C36

In that cohort the checker rejected 10.1% of supported claims on AggreFact-CNN (121 of 1,203) and 37.9% on AggreFact-XSum (36 of 95), below its recall on natural errors (54.9% and 61.2%) and on seeded errors (83.4% and 68.5%).

- Label: separately implemented local validation
- Evidence: `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-CNN/supported_rejection_rate`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-CNN/supported_rejected`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-CNN/supported_n`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-XSum/supported_rejection_rate`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-XSum/supported_rejected`, `results/findings-derived-amendment-5.json#/per_dataset/AggreFact-XSum/supported_n`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/natural_recall`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/natural_recall`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-CNN/all_groups|accepted/seeded_recall`, `results/test-amendment-5-analysis/analysis.json#/seeds/0/AggreFact-XSum/all_groups|accepted/seeded_recall`, `scripts/findings_derived_a5.py`, `results/rerun-amendment-5.json#/matched`
- Display values: 10.1%, 121, 1,203, 37.9%, 36, 95, 54.9%, 61.2%, 83.4%, 68.5%

## C37

A second implementation of the AMENDMENT-5 analysis, importing no producer code (the same producer agent family wrote both), passed 902 of 902 checks and rejected 9 of 9 planted corruptions; the base scores and the first two edit seeds were byte-identical to scores from a separate process the day before (largest difference 0.0).

- Label: separately implemented local validation
- Evidence: `results/amendment-5-validation.json#/n_checks`, `results/amendment-5-validation.json#/recomputed/amendment5/a4-base-check.json/max_abs_diff`, `results/amendment-5-validation.json#/corruption_tests/0/rejected`, `results/amendment-5-validation.json#/corruption_tests/1/rejected`, `results/amendment-5-validation.json#/corruption_tests/2/rejected`, `results/amendment-5-validation.json#/corruption_tests/3/rejected`, `results/amendment-5-validation.json#/corruption_tests/4/rejected`, `results/amendment-5-validation.json#/corruption_tests/5/rejected`, `results/amendment-5-validation.json#/corruption_tests/6/rejected`, `results/amendment-5-validation.json#/corruption_tests/7/rejected`, `results/amendment-5-validation.json#/corruption_tests/8/rejected`, `results/amendment-5-validation.json#/passed`, `results/amendment-5-validation.json#/recomputed/amendment5/byte_identical_to_amendment4`, `results/amendment-5-validation.json#/recomputed/amendment5/a4-seed-check-s0.json/max_abs_diff`, `results/amendment-5-validation.json#/recomputed/amendment5/a4-seed-check-s1.json/max_abs_diff`, `results/rerun-amendment-5.json#/matched`
- Display values: 902, 9, 0.0

## C38

Away from the 0.5 threshold, on the SOTA test files (edit seed 0), the AUROC of seeded edits against supported claims minus the AUROC of natural errors against the same supported claims is +14.7 points on AggreFact-CNN (95% interval 7.5 to 22.6), +0.1 on AggreFact-XSum (-3.2 to 3.6) and -10.1 on WiCE (-15.4 to -5.2), where chance is 0.5 for each AUROC and 0 for the gap. The AggreFact-CNN and WiCE gaps keep the sign they have at 0.5, AggreFact-XSum's interval includes 0, and each verdict is the same on all five edit seeds. The seeded pool is still built from claims scored above 0.5.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/auroc_gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/auroc_gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/auroc_gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/auroc_gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/auroc_gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/auroc_gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/auroc_gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/auroc_gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/auroc_gap_ci95/1`, `PROTOCOL.md`, `AMENDMENT-6.md`, `results/test-amendment-6/analysis.json#/seed_stability_part_a/AggreFact-CNN|auroc_gap/same_verdict_all_seeds`, `results/test-amendment-6/analysis.json#/seed_stability_part_a/AggreFact-XSum|auroc_gap/same_verdict_all_seeds`, `results/test-amendment-6/analysis.json#/seed_stability_part_a/WiCE|auroc_gap/same_verdict_all_seeds`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/auroc_gap_verdict`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/auroc_gap_verdict`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/auroc_gap_verdict`, `results/amendment-6-validation.json#/passed`
- Display values: +14.7, 7.5, 22.6, 95, +0.1, -3.2, 3.6, -10.1, -15.4, -5.2, 0.5, 0

## C39

With the threshold set so that the checker rejects 10% of supported claims, seeded recall minus natural recall is +27.4 points on AggreFact-CNN (15.0 to 42.0), -4.7 on AggreFact-XSum (-14.4 to 7.8) and -22.6 on WiCE (-34.5 to -14.2); chance recall at that threshold is 10% in each arm.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/matched_rejection_rates/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/matched_specificity/0.10/gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/matched_specificity/0.10/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/matched_specificity/0.10/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/matched_specificity/0.10/gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/matched_specificity/0.10/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/matched_specificity/0.10/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/matched_specificity/0.10/gap`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/matched_specificity/0.10/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/matched_specificity/0.10/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/matched_specificity/0.10/realised_rejection_rate`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-XSum/matched_specificity/0.10/realised_rejection_rate`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/matched_specificity/0.10/realised_rejection_rate`, `AMENDMENT-6.md`
- Display values: 10%, +27.4, 15.0, 42.0, -4.7, -14.4, 7.8, -22.6, -34.5, -14.2

## C40

At threshold 0.5 the checker rejects 11.0% of supported claims on AggreFact-CNN and 44.1% on WiCE. Away from that operating point, AggreFact-CNN minus WiCE natural-error AUROC is -8.5 points (-17.5 to 0.0) and natural recall at a matched 10% rejection is -4.2 points (-26.3 to 19.0), against -39.0 at 0.5; both intervals include 0, so the wider spread of natural recall across datasets is not shown apart from the operating point. Seeded AUROC differs by +16.3 (9.9 to 23.2).

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/AggreFact-CNN/at_threshold_0.5/supported_rejection_rate`, `results/test-amendment-6/analysis.json#/part_a/0/per_dataset/WiCE/at_threshold_0.5/supported_rejection_rate`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_natural/point`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_natural/ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_natural/ci95/1`, `results/test-amendment-6/analysis.json#/matched_rejection_rates/0`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/natural_recall_q0.10/point`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/natural_recall_q0.10/ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/natural_recall_q0.10/ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/natural_recall_at_0.5_point`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_seeded/point`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_seeded/ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_seeded/ci95/1`, `results/test-amendment-6/analysis.json`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/auroc_natural/verdict`, `results/test-amendment-6/analysis.json#/part_a/0/cnn_minus_wice/natural_recall_q0.10/verdict`, `AMENDMENT-6.md`
- Display values: 11.0%, 44.1%, -8.5, -17.5, 0.0, 10%, -4.2, -26.3, 19.0, -39.0, 0, +16.3, 9.9, 23.2

## C41

Without negation edits the gaps at 0.5 (edit seed 0) are +24.3 points on AggreFact-CNN (11.4 to 37.8), -15.5 on AggreFact-XSum (-24.5 to -6.4) and -22.8 on WiCE (-33.9 to -12.0), macro -4.6 (-11.2 to 2.1), against a macro of +15.9 (9.9 to 21.7) without entity swaps. These are post-hoc sensitivity analyses; the sign of the macro gap at 0.5 changes with the edit mix.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-CNN/gap`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-CNN/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-CNN/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-XSum/gap`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-XSum/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/AggreFact-XSum/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/WiCE/gap`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/WiCE/gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/negation_excluded/WiCE/gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_negation_excluded/macro`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_negation_excluded/macro_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_negation_excluded/macro_ci95/1`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_entity_excluded/macro`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_entity_excluded/macro_ci95/0`, `results/test-amendment-6/analysis.json#/part_a/0/dataset_level_0.5/macro_entity_excluded/macro_ci95/1`, `results/test-amendment-6/analysis.json#/checks/seed0|entity_excluded_equals_amendment3_max_abs_diff`, `AMENDMENT-6.md`
- Display values: +24.3, 11.4, 37.8, -15.5, -24.5, -6.4, -22.8, -33.9, -12.0, -4.6, -11.2, 2.1, +15.9, 9.9, 21.7

## C42

On the full public release the prespecified pooled (claim-weighted) within-document gap is +28.5 points on AggreFact-CNN (23.8 to 33.3) and +7.3 on AggreFact-XSum (-10.0 to 24.7). Without negation edits the AggreFact-CNN document-weighted gap is +19.6 (14.2 to 25.0; 305 documents, 545 natural errors, 1,754 edits).

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/accepted/gap_pooled`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/accepted/gap_pooled_ci95/0`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/accepted/gap_pooled_ci95/1`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-XSum/accepted/gap_pooled`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-XSum/accepted/gap_pooled_ci95/0`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-XSum/accepted/gap_pooled_ci95/1`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/gap_doc_weighted`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/gap_doc_weighted_ci95/0`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/gap_doc_weighted_ci95/1`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/overlap_documents`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/natural_errors`, `results/test-amendment-6/analysis.json#/part_b/0/within_document/AggreFact-CNN/negation_excluded/seeded_edits`, `results/test-amendment-6/analysis.json#/checks/seed0|AggreFact-CNN|within_document_equals_amendment5_max_abs_diff`, `results/test-amendment-6/analysis.json#/checks/seed0|AggreFact-XSum|within_document_equals_amendment5_max_abs_diff`, `results/test-amendment-5-analysis/analysis.json`, `AMENDMENT-4.md`, `AMENDMENT-6.md`
- Display values: +28.5, 23.8, 33.3, +7.3, -10.0, 24.7, +19.6, 14.2, 25.0, 305, 545, 1,754

## C43

Of the 290 AggreFact-CNN documents that contribute rows absent from the SOTA test file, 203 also hold a row in the SOTA test file (1 of 37 on AggreFact-XSum), so that stratum is a row stratum, not a set of new documents. On the full release the AUROC gap is +13.4 points on AggreFact-CNN (11.0 to 15.8) and +1.1 on AggreFact-XSum (-5.9 to 8.2), read beside the SOTA values, not as a replication.

- Label: separately implemented local validation
- Evidence: `results/test-amendment-6/analysis.json#/part_b_document_overlap_seed0/AggreFact-CNN/not_in_sota_file_overlap_documents`, `results/test-amendment-6/analysis.json#/part_b_document_overlap_seed0/AggreFact-CNN/of_which_hold_a_row_in_the_sota_test_file`, `results/test-amendment-6/analysis.json#/part_b_document_overlap_seed0/AggreFact-XSum/of_which_hold_a_row_in_the_sota_test_file`, `results/test-amendment-6/analysis.json#/part_b_document_overlap_seed0/AggreFact-XSum/not_in_sota_file_overlap_documents`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-CNN/auroc_gap`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-CNN/auroc_gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-CNN/auroc_gap_ci95/1`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-XSum/auroc_gap`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-XSum/auroc_gap_ci95/0`, `results/test-amendment-6/analysis.json#/part_b/0/threshold_free/AggreFact-XSum/auroc_gap_ci95/1`, `AMENDMENT-6.md`
- Display values: 290, 203, 1, 37, +13.4, 11.0, 15.8, +1.1, -5.9, 8.2

## C44

A second implementation of the AMENDMENT-6 analysis, importing no producer code (the same producer agent family wrote both), passed 2,206 of 2,206 checks and rejected 8 of 8 planted corruptions.

- Label: separately implemented local validation
- Evidence: `results/amendment-6-validation.json#/n_checks`, `results/amendment-6-validation.json#/corruption_tests/0/rejected`, `results/amendment-6-validation.json#/corruption_tests/1/rejected`, `results/amendment-6-validation.json#/corruption_tests/2/rejected`, `results/amendment-6-validation.json#/corruption_tests/3/rejected`, `results/amendment-6-validation.json#/corruption_tests/4/rejected`, `results/amendment-6-validation.json#/corruption_tests/5/rejected`, `results/amendment-6-validation.json#/corruption_tests/6/rejected`, `results/amendment-6-validation.json#/corruption_tests/7/rejected`, `results/amendment-6-validation.json#/passed`, `results/amendment-6-validation.json#/n_failed`
- Display values: 2,206, 8
