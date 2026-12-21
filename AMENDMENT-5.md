# AMENDMENT-5: the AMENDMENT-4 design run to a verdict in a new folder

Written 2026-12-12 and sealed in results/freeze-amendment-5.json together with scripts/amendment5_score.py, scripts/amendment5_launch.sh and the AMENDMENT-4 scripts it reuses, before any row was scored for it. PROTOCOL.md, AMENDMENT-1.md to AMENDMENT-4.md, their seals and every earlier results directory stay as they are; results/test-amendment-4/ is read, never written.

## Why

The AMENDMENT-4 scoring run (launched 2026-12-11 19:42:23, pid 65111) stopped on 11 Dec around 20:30, while the laptop ran out of memory, during edit seed 2 (576 of 2,647 edits in results/test-amendment-4/score-progress.jsonl, batch time rising from 41 to 123 s). Its log holds only the launch line; there is no receipt, no analysis and no validation. Its kept first outputs are cohort.jsonl, base-scores.jsonl (2,020 rows), sota-rescore-check.json, seeded-scores-s0.jsonl and seeded-scores-s1.jsonl (2,647 rows each), and the edited text of seeds 0 to 2 in private/. scripts/amendment4_score.py refuses to overwrite its outputs and has no resume, so finishing needs a new folder.

## What was known before the seal

Row counts of the AMENDMENT-4 partial files only. No stage computed a within-document gap, verdict or interval from them (CONTINUATION.md, stages after 20:30 on 11 Dec), and none was computed for this amendment. The AMENDMENT-4 cohort counts and its 344-row rescoring check (largest difference 2.9e-6, 0 decision flips) were known.

## Design

Everything AMENDMENT-4.md fixes stays fixed: the cohort (AggreFact-CNN and AggreFact-XSum test cut of aggre_fact_final.csv, sha256 4dc307ee...dce45, documents holding both gold labels), the sealed scorer (src/scorer.Scorer, float32 on MPS, threshold 0.5), the sealed accepted-only edits for seeds 0 to 4, the analysis (scripts/analyse_amendment4.py, unchanged, run with `--in results/test-amendment-5 --out results/test-amendment-5-analysis`) and the reading rule in AMENDMENT-4.md "Reading rule, fixed before the numbers", word for word.

What changes:

1. Output folder results/test-amendment-5/ (edited text in private/test-a5-seeded-s{0..4}.jsonl); receipts in results/test-amendment-5-receipts/; launcher log results/logs/amendment-5-launch.log.
2. One process per stage (base, then seeds 0 to 4), each through `prt heavy` with PRT_HEAVY_GB=10 and its own receipt. A stage writes its files only when it has finished (temporary file, then a hard link that fails if the final name exists). Rerunning scripts/amendment5_launch.sh skips finished stages, so a stop loses at most the stage in progress. Each attempt of a stage gets a new receipt number; a process start without a receipt is a stopped attempt and is listed as one.
3. Every row is scored again, base and all five seeds; the AMENDMENT-4 partial files are not used for any result. They give a same-checkpoint comparison instead: a4-base-check.json (2,020 base rows) and a4-seed-check-s0.json, a4-seed-check-s1.json (by edit uid), with the PROTOCOL.md tolerance of 1e-4 and decision flips counted. If a base score lands on the other side of 0.5 than in AMENDMENT-4, the accepted set and so the edits can differ; the uid counts in those files show it.

## Reporting

The primary is the one AMENDMENT-4.md names: edit seed 0, all system groups, document-weighted within-document gap per dataset, its verdict against +29.2 (AggreFact-CNN) and +4.0 (AggreFact-XSum), with the held-out stratum (rows not in the SOTA test file) beside it under the same rule, the five-seed stability, and the system-mix caveat. A missed target, an interval that includes 0 or a reversed sign is reported as it is. The question this answers is whether the dataset-level seeded-minus-natural gap survives when natural errors and seeded edits come from the same documents.

## Commands

Launch (detached; the launcher calls prt heavy for each scoring stage, then the light analysis):
`cd . && nohup bash scripts/amendment5_launch.sh >> results/logs/amendment-5-launch.log 2>&1 &`

One scoring stage by hand:
`cd ../../toolkit && PRT_HEAVY_GB=10 RECEIPT_TIMEOUT=7200 python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py <receipt> -- ./environment/.venv/bin/python ./scripts/amendment5_score.py --stage seed --seed <n>`

## Failure handling

Both scripts check all six seals; the scorer also checks the csv hash. A stopped stage leaves only progress lines and is run again by the launcher; a stage found half written (some of its files present) refuses to run and needs a further amendment. Kept files are never edited. If a comparison with AMENDMENT-4 exceeds its tolerance, the analysis still runs and the difference is reported beside it.
