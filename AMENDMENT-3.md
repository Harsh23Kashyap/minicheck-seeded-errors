# AMENDMENT-3: the gap within documents, without entity swaps, and the AggreFact-CNN minus WiCE difference

Written 2026-12-11, after a second 10-model review of the package and before any number below was computed (the overlap counts too). Sealed in results/freeze-amendment-3.json together with scripts/analyse_amendment3.py. PROTOCOL.md, AMENDMENT-1.md, AMENDMENT-2.md, their seals and every file in results/test/, results/test-amendment-1/ and results/test-amendment-2/ stay as they are. No claim is scored again and no model is called.

## Why

1. Natural errors are the label-0 claims and seeded errors are edits of label-1 claims, so the two arms are different rows. The per-dataset gaps compare them on the same datasets, not on the same documents. A document effect (long or hard documents holding more of one arm) could move a dataset-level gap. AggreFact documents carry several system summaries, so they can hold both arms; each WiCE claim has its own evidence, so WiCE may have few documents with both.
2. Entity swaps are the weakest edit type and the two AI markers place them on either side of the 80% validity floor (39 of 50 and 42 of 50). The per-dataset gaps without entity swaps were not shown.
3. AggreFact-CNN against WiCE was read from two intervals that do not overlap, not from an interval on their difference.
4. The judge truncated documents at 18,000 characters and the share of truncated prompts was not reported beside its marks.

## What is computed

scripts/analyse_amendment3.py reads only results/test/base-scores.jsonl, results/test/seeded-scores-s{0..4}.jsonl, results/test-amendment-2/seeded-rejected-scores-s{0..4}.jsonl, results/test-amendment-2/judge-marks.jsonl and results/test-amendment-2/analysis.json, records their sha256, and writes results/test-amendment-3/analysis.json and progress.jsonl. For each edit seed 0 to 4:

1. Overlap counts per dataset, reported first: documents, documents with a natural error, documents with an accepted-source edit, documents with both, and the natural errors that sit in documents with both.
2. Within-document gap (accepted-only construction, the sealed one). A document is a cluster of the sealed loader (sha1 of the document text). Over the documents of one dataset that hold at least one natural error and at least one seeded edit, the mean of (seeded recall in the document minus natural recall in the document), each document weighted equally. Beside it, the pooled gap over the same documents (seeded recall of all their edits minus natural recall of all their natural errors). Interval: 10,000 resamples of that dataset's overlap documents, numpy default_rng([edit seed, dataset index]) with integers(0, K, K) per resample over the sorted cluster ids, percentile 95%. The same is computed with entity swaps removed and, as an upper bound only, with the rejected-source edits added (AMENDMENT-2 showed those are caught more often, so adding them can only raise seeded recall).
3. Dataset-level accepted-only gaps per dataset and macro, with and without entity swaps, by the sealed AMENDMENT-2 functions (joint document-cluster resampling, bootstrap seed equal to the edit seed). The all-type values are checked against results/test-amendment-2/analysis.json and the largest absolute difference is recorded.
4. AggreFact-CNN minus WiCE: the difference of the dataset-level accepted-only gaps, with the interval of that difference over the same joint resamples, with and without entity swaps; and the difference of the two within-document gaps (independent resamples, since the datasets share no document; the count of clusters found in more than one dataset is recorded).
5. Judge truncation: the share of the 200 judged edits whose document was cut at 18,000 characters, with a Wilson interval, and per dataset.

Edit seed 0 is the result read below, as in PROTOCOL.md; seeds 1 to 4 each get their own interval and give the spread. Seeds are not pooled, because the negation edit has no random choice and would be counted five times.

## Reading rule, fixed before the numbers

- Floor: a dataset's within-document gap is read only if its overlap has at least 20 documents, 30 natural errors and 30 seeded edits (the protocol's floor for a dataset entering the primary). Below that it is reported as a count and a descriptive value, with no verdict.
- Above the floor, for edit seed 0: the within-document result holds the dataset's sign if the document-weighted gap has the sign of the dataset-level accepted-only gap and its 95% interval excludes 0; it reverses the sign if it has the opposite sign and the interval excludes 0; otherwise its interval includes 0, and the dataset-level gap is then not shown to survive matching by document. The pooled form is read beside it and does not change the verdict.
- The verdict is called stable if seeds 0 to 4 give the same one.
- AggreFact-CNN and WiCE differ in gap if the 95% interval of the seed-0 dataset-level difference excludes 0. The within-document difference is read only if both datasets pass the floor.
- Entity swaps: if removing them changes the sign of a dataset-level gap, or whether its interval excludes 0, FINDINGS.md says the gap depends on entity swaps for that dataset.
- None of this replaces the sealed primary (seed 0 accepted-only macro gap +6.36, 0.58 to 12.07) or the AMENDMENT-2 results.

## Command

Analysis (light, about a minute, run directly with a receipt):
`cd . && environment/.venv/bin/python scripts/receipt.py results/test-amendment-3-receipt.json.gz -- environment/.venv/bin/python scripts/analyse_amendment3.py`

A clean rerun or second implementation writes elsewhere: `scripts/analyse_amendment3.py --out <dir>`.

## Failure handling

The script checks all four seals and refuses to overwrite its output. A crashed run keeps its partial files and receipt; a correction gets AMENDMENT-4.md and a new directory.

## Checked before the seal

On synthetic clusters the document-weighted and pooled gaps and all 10,000 resampled values matched a brute-force loop to within 2e-16 (private/scratch/a3-smoke/smoke.py). numpy prints an "invalid value encountered in matmul" warning on this laptop during that check although every value matched; it is noted here so a reader of the log does not take it for a failure.
