# AMENDMENT-2: seeding the rejected supported claims, a score-blind local judge, and four checks

Written 2026-12-10, after a 10-model review of the finished package, before any number below was computed. Sealed in results/freeze-amendment-2.json together with the three scripts it names. PROTOCOL.md, results/freeze.json, AMENDMENT-1.md and every file in results/test/ and results/test-amendment-1/ stay as they are.

## Why

1. Selection. The sealed cohort seeds only gold-supported claims that MiniCheck-FT5 accepts (score above 0.5), while the natural errors are every label-0 claim, with no filter. The filter removes 163 of 898 supported test claims (55 of 502 in AggreFact-CNN, 59 of 285 in AggreFact-XSum, 49 of 111 in WiCE), a different share per dataset. The per-dataset gaps (AggreFact-CNN +29.2, WiCE minus 14.0) could therefore come partly from conditioning on acceptance rather than from where the error came from.
2. Audit. PROTOCOL.md Methods 3 says "a reader marks each edit" and Unrun says "blind hand audit". The 200 edits were marked by the stage agent (Claude, a closed-weight model), not by a human reader. AMENDMENT-1 did not record this. This amendment records it: an AI marker replaced the sealed human reader, and the gap with low-validity types dropped (+15.9, 9.9 to 21.7) is exploratory.
3. Miss estimate. The error-seeding estimate in secondary 3 scales the caught natural errors, which needs the gold labels to know which rejections are errors. It is an oracle-assisted diagnostic, not the label-free estimator the Question describes. The per-dataset ratios had no intervals.
4. WiCE maps both partially_supported and not_supported to 0, so its natural errors mix two kinds.
5. AggreFact-CNN has 559 test rows here and 558 in LLM-AggreFact; the difference was not examined.

## What is added

1. scripts/amendment2_score.py. First it regenerates the seed-0 edits of the accepted claims with the sealed generator and stops before any scoring unless all 1,696 match the kept private/test-seeded-s0.jsonl. Then it applies the same generator (src/seed.seed_all, same spaCy model, edit seeds 0 to 4) to the 163 supported test claims with score at or below 0.5 and scores the edits with the sealed scorer and settings. Outputs: results/test-amendment-2/seeded-rejected-scores-s{0..4}.jsonl and generator-check.json; edited text goes to private/test-seeded-rejected-s{0..4}.jsonl only.
2. scripts/amendment2_judge.py. qwen2.5:7b-instruct-q4_K_M on the shared ollama server (num_ctx 8,192, temperature 0, seed 20261210, JSON reply) re-marks the 200 audit edits. The prompt holds the document (first 18,000 characters), the original claim and the edited claim; it holds no MiniCheck score, no earlier mark and no edit type. NOT_SUPPORTED marks the edit a real error. Output: results/test-amendment-2/judge-marks.jsonl (no text); raw replies in private/judge-raw.jsonl.
3. scripts/analyse_amendment2.py, reading only kept files:
   - Per dataset and edit seed: natural recall, seeded recall and gap under three constructions: accepted-only (the sealed one), rejected-source only, and unfiltered (accepted plus rejected sources). Also the paired difference between the unfiltered and accepted-only gaps, and the macro and natural-count-weighted combinations of both constructions.
   - The judge: agreement and Cohen's kappa with the earlier AI marks (interval from 10,000 resamples of the 200 edits, treated as independent), per-type validity with Wilson intervals, and the gap with any type under 80% judge validity dropped.
   - Miss estimates per dataset and in total, with ratio-to-truth intervals: oracle-assisted (sealed definition: caught natural errors scaled by seeded recall) and observable (every rejection scaled by seeded recall, which needs no labels and counts false alarms as caught errors), each with accepted-only and unfiltered seeded recall.
   - WiCE: natural recall split by the original label (partially_supported, not_supported), and the gap of each split against seeded recall, with cluster intervals; seeded recall by dataset and edit type with Wilson intervals (cluster interval on the gap only when a cell has at least 20 edits, the protocol's floor).
   - AggreFact-CNN rows: duplicate document and summary pairs, empty rows, and the range of BAcc when any one row is left out.

Every interval is a 10,000-resample document-cluster percentile bootstrap that draws resamples exactly as the sealed src/stats.cluster_bootstrap does (bootstrap seed equal to the edit seed), computed from per-cluster counts. On synthetic scores the script's macro gap and miss-ratio intervals matched the sealed functions to the last digit (private/scratch/a2-smoke/exact.py), and on the real files it repeats that check against results/test-amendment-1/summary.json and records the difference.

## Reading rule, fixed before the numbers

- For AggreFact-CNN and WiCE: the gap is not explained by conditioning on acceptance if the unfiltered gap has the same sign as the accepted-only gap and its 95% interval excludes 0. If the sign changes or the interval includes 0, selection is not excluded for that dataset, and FINDINGS.md says so beside the sealed result.
- The sealed primary (seed 0, accepted-only macro gap +6.36, 0.58 to 12.07) is not replaced. The unfiltered macro gap is read by the same decision rule as a secondary result, next to the per-dataset gaps, and seeds 1 to 4 give its spread.
- The judge does not replace the earlier marks and neither is a human audit. If its per-type validities agree with the earlier ones on which types pass 80%, the sensitivity result is reported as unchanged by the choice of AI marker; otherwise both are shown. +15.9 stays exploratory either way.

## Commands

Scoring (MiniCheck-FT5, about 8.5 GB peak):
`cd ../../toolkit && PRT_HEAVY_GB=10 python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py ./results/test-amendment-2-score-receipt.json.gz -- ./environment/.venv/bin/python ./scripts/amendment2_score.py`

Judge (shared ollama server, 4-bit 7B):
`cd ../../toolkit && PRT_HEAVY_GB=6 python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py ./results/test-amendment-2-judge-receipt.json.gz -- ./environment/.venv/bin/python ./scripts/amendment2_judge.py`

Analysis (light, run directly after both):
`cd . && environment/.venv/bin/python scripts/receipt.py results/test-amendment-2-analyse-receipt.json.gz -- environment/.venv/bin/python scripts/analyse_amendment2.py`

## Failure handling

Each script checks all three seals and refuses to overwrite its outputs. A crashed run keeps its partial files and progress log; a correction gets AMENDMENT-3.md and a new directory.
