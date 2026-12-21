# AMENDMENT-4: a powered within-document gap on the full public AggreFact release

Written 2026-12-11 in fix round 3, after the third 10-model review, and sealed in results/freeze-amendment-4.json together with scripts/amendment4_score.py and scripts/analyse_amendment4.py before any row of the new cohort was scored. PROTOCOL.md, AMENDMENT-1.md to AMENDMENT-3.md, their seals and every earlier results directory stay as they are.

## Why

AMENDMENT-3 found too few documents holding both a natural error and a seeded edit in the SOTA subset (13 on AggreFact-CNN, 15 on AggreFact-XSum, 1 on WiCE), so the within-document gap had no verdict. Its descriptive values (+12.8 on AggreFact-CNN, +22.2 on AggreFact-XSum) also sit away from the dataset-level gaps (+29.2, +4.0). The same pinned repository holds the full release, data/aggre_fact_final.csv (all system groups, 10,066 rows, sha256 4dc307ee41129e9fd5dfb3b6b4dfb276b22e60b7bde1a3775941cecdb58dce45), which was already in the shared cache. FINDINGS.md called the gated LLM-AggreFact release "the only route" to enough documents; that sentence was wrong, and this amendment uses the public file instead. WiCE gains nothing here (each WiCE claim has its own evidence), so the WiCE within-document gap stays unrun.

## What was known before the seal

Label-only counts from the csv, with no score: after keeping each identical (document, summary) pair once and dropping 1 pair whose copies disagree on the label, the test cut holds 3,128 AggreFact-CNN and 1,660 AggreFact-XSum rows. Documents holding at least one label-0 and at least one label-1 row: 330 on AggreFact-CNN (1,792 rows: 589 natural errors, 1,203 supported claims) and 80 on AggreFact-XSum (228 rows: 133 natural errors, 95 supported). Of these rows, 307 and 37 are also in the SOTA test file and were scored by the sealed run; AMENDMENT-3's descriptive within-document values come from 13 and 15 of those documents. The other 1,485 and 191 rows have never been scored. A fake-scorer smoke test checked the code (private/scratch/a4-smoke/smoke.py: document-weighted gaps equal a brute-force loop within 6e-17); its numbers are random and say nothing about MiniCheck.

## Cohort and runs

1. Cohort: the rows above (AggreFact-CNN and AggreFact-XSum, test cut, documents with both gold labels). Gold labels choose the cohort; no score does. Documents are clusters by sha1 of the document text, as in src/data.py.
2. Score every cohort row with the sealed scorer (src/scorer.Scorer, float32 on MPS, threshold 0.5).
3. Rescoring check: the 344 cohort rows that are in the SOTA test file get new scores, compared with results/test/base-scores.jsonl (tolerance 1e-4 as in PROTOCOL.md Rerun tolerance; decision flips counted).
4. For edit seeds 0 to 4, build the sealed accepted-only edits (src/pipeline.build_seeded: label-1 rows scored above 0.5, the four sealed edit types) and score them. Edited claim text stays in private/.
5. Analysis (scripts/analyse_amendment4.py): the AMENDMENT-3 within-document gap (scripts/analyse_amendment3.within_gap), per dataset and edit seed, in three strata: all system groups (primary), rows not in the SOTA test file (never scored before this amendment), rows in the SOTA test file. Entity-excluded edits are analysed for all system groups. Document-weighted gap with its pooled form beside it, 10,000 resamples of the overlap documents, percentile 95% interval.

## Reading rule, fixed before the numbers

- Primary: edit seed 0, all system groups, document-weighted within-document gap, per dataset. Floor as in AMENDMENT-3: at least 20 documents, 30 natural errors and 30 seeded edits; below it, descriptive only.
- Verdict against the sealed SOTA dataset-level accepted-only gap of the same seed (results/test-amendment-2/analysis.json; seed 0: AggreFact-CNN +29.2, AggreFact-XSum +4.0): "holds the dataset sign" if the gap has that sign and its interval excludes 0; "reverses the dataset sign" if it has the opposite sign and its interval excludes 0; otherwise "interval includes 0", and the dataset-level gap is not shown to survive matching by document.
- Stable if seeds 0 to 4 give the same verdict. The five edit seeds are robustness draws on one fixed natural arm, not replications.
- The held-out stratum (rows not in the SOTA file) is read by the same rule beside the primary and does not replace it. The full release mixes older summarizers with SOTA ones, so this cohort is not the SOTA population; a within-document value that differs from the SOTA dataset-level gap can reflect the system mix as well as document matching, and FINDINGS.md must say so.
- The size of the within-document gap is compared with the dataset-level gap only descriptively; the two come from different cohorts, so no interval is put on their difference.
- None of this replaces the sealed primary (+6.36, 0.58 to 12.07) or the AMENDMENT-2 and AMENDMENT-3 results.

## Commands

Scoring (heavy, model inference, about 2.5 to 3 hours on this laptop; peak about 8.5 GB as on the development slice):
`cd ../../toolkit && PRT_HEAVY_GB=10 RECEIPT_TIMEOUT=36000 python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py ./results/test-amendment-4-score-receipt.json.gz -- ./environment/.venv/bin/python ./scripts/amendment4_score.py`

Analysis (light, run directly after scoring ends):
`cd . && environment/.venv/bin/python scripts/receipt.py results/test-amendment-4-analyse-receipt.json.gz -- environment/.venv/bin/python scripts/analyse_amendment4.py`

scripts/amendment4_launch.sh runs both in order, detached, with its log at results/logs/amendment-4-launch.log.

## Failure handling

Both scripts check all five seals and refuse to overwrite their outputs; the scorer also checks the csv hash. A crashed run keeps its partial files, progress log and receipt; a correction gets AMENDMENT-5.md and a new directory. If the rescoring check exceeds its tolerance, the analysis still runs and the difference is reported beside it.
