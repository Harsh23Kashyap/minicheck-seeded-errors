# Seeded errors versus natural errors for MiniCheck-FT5

[Open the website](https://harsh-minicheck-error-study.dhruv249983.chatgpt.site) · [Browse the source](https://github.com/Harsh23Kashyap/minicheck-seeded-errors)

**Project guide:** [Results and limitations](FINDINGS.md) · [Study plan](PROTOCOL.md) · [Website setup](website/README.md) · [Release notes](SOURCE_RELEASE_NOTES.md)

An independent study of "MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents" (Liyan Tang, Philippe Laban and Greg Durrett, EMNLP 2024, DOI 10.18653/v1/2024.emnlp-main.499, arXiv:2404.10774); not affiliated with or endorsed by its authors.

## The question

A common way to estimate what a checker misses, when nobody has labelled the outputs, is to insert known errors and count how many it catches. Does the catch rate of MiniCheck-FT5 on inserted (seeded) errors match its catch rate on the natural errors that human annotators labelled in the same datasets? None of the three test sets used here is LLM output: Appendix C.1 of the paper describes the AggreFact SOTA claims as summaries "generated from SOTA finetuned summarizers" and WiCE as "naturally occurring claims from Wikipedia and their cited documents".

## The finding

Recall is the share of unsupported claims the checker rejects (score at or below 0.5). Seeded errors are one of four deterministic edits (number change, date shift, same-document entity swap, negation) applied to supported claims. The sealed construction seeds only supported claims the checker had accepted; the unfiltered construction (AMENDMENT-2) also seeds the 163 it had rejected. Intervals are 95% document-cluster bootstrap intervals, 10,000 resamples.

| Dataset | Natural recall | Seeded recall, accepted-only | Gap, accepted-only (points) | Gap without entity swaps (points) | Gap, unfiltered (points) |
|---|---|---|---|---|---|
| AggreFact-CNN | 50.9% (29 of 57) | 80.0% (918 of 1,147) | +29.2 (16.1 to 42.7) | +38.3 (25.4 to 51.6; 764 edits) | +31.1 (18.0 to 44.3) |
| AggreFact-XSum | 69.2% (189 of 273) | 73.2% (314 of 429) | +4.0 (-3.1 to 11.0) | +17.2 (9.9 to 24.5; 265 edits) | +7.9 (1.1 to 14.6) |
| WiCE | 89.9% (222 of 247) | 75.8% (91 of 120) | -14.0 (-23.1 to -5.6) | -7.8 (-17.4 to 1.2; 78 edits) | -4.2 (-10.2 to 1.6) |

- At threshold 0.5, seeded recall spans 6.8 points across the three datasets (73.2% to 80.0%) while natural recall spans 39.0 points (50.9% to 89.9%) (descriptive; the spans have no interval of their own). The checker also rejects 11.0% of supported claims on AggreFact-CNN against 44.1% on WiCE at that threshold, so this spread is not separated from the operating point (next bullet).
- Away from the 0.5 threshold (AMENDMENT-6, sealed before computing, no model call; SOTA test files, edit seed 0): the AUROC of seeded edits against supported claims minus the AUROC of natural errors against the same supported claims is +14.7 points on AggreFact-CNN (7.5 to 22.6), +0.1 on AggreFact-XSum (-3.2 to 3.6) and -10.1 on WiCE (-15.4 to -5.2); chance is 0.5 for each AUROC and 0 for the gap. AggreFact-CNN and WiCE keep the sign they have at 0.5, AggreFact-XSum's interval includes 0, and each verdict is the same on all five edit seeds. With the threshold set so the checker rejects 10% of supported claims (chance recall 10%), the recall gaps are +27.4 (15.0 to 42.0), -4.7 (-14.4 to 7.8) and -22.6 (-34.5 to -14.2). Across datasets, AggreFact-CNN minus WiCE natural-error AUROC is -8.5 (-17.5 to 0.0) and natural recall at a matched 10% rejection -4.2 (-26.3 to 19.0), against -39.0 at 0.5, so the wider spread of natural recall is not shown apart from the operating point. The seeded pool is still built from claims scored above 0.5.
- Without negation edits (post-hoc), the gaps at 0.5 are +24.3 on AggreFact-CNN (11.4 to 37.8), -15.5 on AggreFact-XSum (-24.5 to -6.4) and -22.8 on WiCE (-33.9 to -12.0), macro -4.6 (-11.2 to 2.1), against a macro of +15.9 (9.9 to 21.7) without entity swaps: the sign of the macro gap at 0.5 changes with the edit mix.
- AggreFact-CNN minus WiCE, accepted-only, a post-hoc sensitivity analysis: +43.2 points (27.7 to 59.2), and +46.1 (30.2 to 62.3) without entity swaps. Of the 43.2 points, 39.0 are natural recall and 4.2 are seeded recall, and the seeding pools were filtered differently (11.0% of supported claims rejected on AggreFact-CNN, 44.1% on WiCE). The interval excludes 0 on all five edit seeds (lowest lower end 24.7); the seeds are robustness draws of the edits on one fixed natural arm, not replications.
- Entity swaps, a post-hoc sensitivity analysis: AggreFact-CNN is positive with and without them. Without them the WiCE interval includes 0 and the AggreFact-XSum interval excludes it. No paired interval on the change was computed, so this is a change in which intervals exclude 0, not a measured dependence.
- Selection: edits of the 163 rejected claims are caught 97.9%, 91.5% and 95.7% of the time (141, 117 and 117 edits). These rates are below 100%, so some of those edits crossed back above 0.5 and adding them does not raise seeded recall by construction; on these data it raised it on every dataset. The unfiltered arm is therefore a source-pool sensitivity analysis, not a bound. By the sealed AMENDMENT-2 rule the AggreFact-CNN gap is not explained by conditioning on acceptance (+31.1, 18.0 to 44.3), while for WiCE selection is not excluded and a negative gap is not established (-4.2, -10.2 to 1.6). The rule does not address the different filtering of the two pools.
- Same datasets, not same documents: natural errors and seeds are different claims. Only 13 of 384 AggreFact-CNN documents, 15 of 483 AggreFact-XSum documents and 1 of 355 WiCE documents hold both a natural error and an accepted-source edit, below the sealed floor of 20, so the within-document gap is descriptive only: AggreFact-CNN +12.8 (-13.5 to 40.4), AggreFact-XSum +22.2 (-4.4 to 50.0). Both move away from the dataset-level gaps (+29.2 and +4.0), so those gaps are not confound-controlled.
- Same documents (AMENDMENT-5, the AMENDMENT-4 design run to a verdict into a new folder, sealed before scoring): on the full public AggreFact release at the pinned commit (all system groups), with natural errors and edits taken from the same documents, edit seed 0, document-weighted, the gap is +24.7 points on AggreFact-CNN (19.7 to 29.7; 310 documents, 550 natural errors, 2,555 edits; natural recall 54.9%, seeded 83.4%) and +12.2 on AggreFact-XSum (-3.8 to 28.5; 52 documents, 85 natural errors, 92 edits). The prespecified pooled (claim-weighted) gap is +28.5 on AggreFact-CNN (23.8 to 33.3) and +7.3 on AggreFact-XSum (-10.0 to 24.7); without negation edits the AggreFact-CNN document-weighted gap is +19.6 (14.2 to 25.0; 305 documents). AggreFact-CNN keeps the sign of its +29.2 dataset-level gap on all five edit seeds (+24.7 to +26.1) and on the 290 documents that contribute rows absent from the SOTA test file (previously unscored rows; +26.0, 20.7 to 31.3). That is a row stratum, not a set of new documents: 203 of the 290 also hold SOTA-file rows (1 of 37 on AggreFact-XSum), and the chronology of what was scored before is the one AMENDMENT-4 records. The AggreFact-XSum interval includes 0 on four of five seeds and on its 37 such documents (+8.1, -11.7 to 27.0). So on the full-release cohort the same-documents objection is answered for AggreFact-CNN, for the document only (not for summarizer, source selection or edit type), and not for AggreFact-XSum; WiCE is not in the release. The release mixes older summarizers with SOTA ones, so the comparison with +29.2 and +4.0 is descriptive only (4.5 points below and 8.2 above, no interval on either difference). Supported-claim rejection in this cohort: 10.1% (121 of 1,203) and 37.9% (36 of 95).
- The sealed primary endpoint, the macro average of the three accepted-only gaps, is +6.36 points (0.58 to 12.07). It averages gaps of opposite sign and holds no between-dataset variance, so the per-dataset gaps above are the result to read. The point estimate is below the +10 the hypothesis predicted, but the interval does not exclude +10, and the development slice had already shown the same sign pattern before the seal.
- Control: weighting each dataset by its natural error count gives -1.26 points (-6.66 to 3.91), which is inconclusive. A checker that rejects at random has an expected gap of 0; MiniCheck-FT5 rejected 11.0% (55 of 502), 20.7% (59 of 285) and 44.1% (49 of 111) of supported claims on the three datasets.
- Missed errors: the checker accepted 137 of the 577 natural errors. The sealed error-seeding estimate needs the gold labels, so it is an oracle-assisted diagnostic: 147.2 in total (ratio 1.07, 0.80 to 1.46), close only because it is 7.2 against 28 on AggreFact-CNN (0.26, 0.15 to 0.44) and 70.7 against 25 on WiCE (2.83, 1.57 to 5.38). The predicted undercount failed. An observable counting rule needs no labels on the checked claims but draws its seeds from gold-supported claims (an oracle-clean seed pool), so it is not label-free end to end; it gives 198.1 (1.45, 1.10 to 1.94) with accepted-only seeded recall.

Full results, limits and what failed: FINDINGS.md. Every number on the site and in CLAIMS.md is re-read from its JSON source by `validate/check_claims.py` (352 checks over 44 claims). FINDINGS.md has an Errata section for earlier wording that this round withdrew.

## What was reproduced

The released MiniCheck-FT5 checkpoint (lytang/MiniCheck-Flan-T5-Large, revision 96eafd01) at threshold 0.5 gave balanced accuracy 69.96 on AggreFact-CNN, 74.26 on AggreFact-XSum and 72.87 on WiCE, against 69.9, 74.3 and 72.2 in Table 2 of the paper (mean 72.36 against 72.1, the mean of those three Table 2 cells, derived here). The paper's 10-dataset average of 74.7 was not reproduced: the LLM-AggreFact release is gated behind a terms click-through that was not accepted, so the three datasets were rebuilt from their public originals (AggreFact-CNN has 559 test claims here against 558 in the paper).

## What was extended and measured

The seeded-versus-natural recall gap on the same datasets, per dataset and as a sealed macro average; five edit seeds as robustness draws on one fixed natural arm (accepted-only macro gap 6.36 to 8.03, every interval above 0); per edit type recall; and AMENDMENT-2, sealed before its numbers existed: the unfiltered construction above, WiCE split by original label (191 of 215 partially supported and 31 of 32 not supported claims caught, so partial-support labels do not explain the negative accepted-only gap), the AggreFact-CNN row check (559 rows hold 558 distinct pairs; leaving any one row out keeps balanced accuracy between 69.52 and 70.41), and a score-blind local judge for the 200-edit validity audit. AMENDMENT-3, sealed after the per-dataset gaps and the entity-excluded macro had been seen (see the Errata in FINDINGS.md), adds the within-document gap, the gaps without entity swaps, an interval on the AggreFact-CNN minus WiCE difference and the judge's truncation rate (1 of 200 documents cut at 18,000 characters, Wilson 0.09% to 2.8%), all from the kept score files with no model call; its contrasts are post-hoc sensitivity analyses. AMENDMENT-4, sealed before any new row was scored, measures the within-document gap on the full public AggreFact release at the pinned commit (all system groups: 330 AggreFact-CNN and 80 AggreFact-XSum test documents with both gold labels). Its scoring stopped unfinished on 11 December during the third of five edit seeds (seed 2, 576 of 2,647 edits), with no receipt and no analysis. AMENDMENT-5 ran the same design into results/test-amendment-5, one process and one receipt per stage so a stop keeps finished seeds; all six scoring stages and the analysis exited 0 on 12 December, and the base scores and seeds 0 and 1 are byte-identical to the stopped run's files. Its results are the Same documents bullet above. AMENDMENT-6, sealed before any of its values were computed and run on the kept score files with no model call, adds the AUROC and matched-specificity comparisons, the negation-excluded and single-type gaps, the pooled within-document gap and the document overlap of the rows absent from the SOTA file; its contrasts are post-hoc sensitivity analyses.

The audit was marked first by an AI agent (Claude) in place of the human reader the protocol named, then by the local judge (qwen2.5:7b-instruct, 4-bit). They agree on 192 of 200 edits (Cohen's kappa 0.62, 0.32 to 0.83) and judge 39 (78%, Wilson 65% to 87%) and 42 of 50 entity swaps real, so they disagree on whether entity swap clears the 80% floor. Edits are therefore candidate seeded errors. The macro gap without entity swaps, +15.9 points (9.9 to 21.7), is never quoted in place of the primary. No person has checked either set of marks.

## The application

`website/` is a single page that shows the per-dataset gaps and a case bench: pick a dataset and a document that holds both a natural error and a seeded edit (13, 15 and 1 such documents with accepted-source edits), see where each claim's score falls on that dataset's score spread, and export the case as JSON. `website/tools/check_case.py` checks an exported case against the score files. No claim or document text is shipped, only scores and row ids.

## Run it

Environment, checkpoint and data: `environment/README.md` (uv, Python 3.12, the 3.13 GB checkpoint kept outside the package).

```
# tests
environment/.venv/bin/python -m pytest -q tests
# validators on the saved outputs
environment/.venv/bin/python validate/validate_extension.py --out "$(mktemp -d)/extension-validation.json"
environment/.venv/bin/python -B validate/validate_amendment2.py --out "$(mktemp -d)/amendment-2-validation.json"
environment/.venv/bin/python -B validate/validate_amendment3.py --out "$(mktemp -d)/amendment-3-validation.json"
python3 validate/check_claims.py
# clean rerun of the sealed run into new folders, from a second environment built from environment/uv.lock with caches off
# (about 5 hours on an M4 Pro; scripts/rerun_launch_2.sh is the launcher used here)
environment/.venv-rerun/bin/python scripts/rerun_clean.py --out results/rerun-new/test --private private/rerun-new
# clean rerun of the AMENDMENT-2 steps (judge needs an ollama server with qwen2.5:7b-instruct-q4_K_M; scripts/rerun_launch_4.sh is the launcher used here)
environment/.venv-rerun/bin/python -B scripts/rerun_amendment2.py judge --out results/rerun-new/test-amendment-2 --private private/rerun-new
# AMENDMENT-3 analysis into a new folder (seconds, no model; scripts/rerun_launch_5.sh is the clean-rerun launcher used here)
environment/.venv/bin/python -B scripts/analyse_amendment3.py --out results/rerun-new/test-amendment-3
# AMENDMENT-5 analysis into a new folder (no model; scripts/rerun_launch_7.sh is the clean-rerun launcher used here), then its second implementation
environment/.venv/bin/python -B scripts/analyse_amendment4.py --in results/test-amendment-5 --out results/rerun-new/test-amendment-5-analysis
environment/.venv/bin/python -B validate/validate_amendment5.py --out "$(mktemp -d)/amendment-5-validation.json"
# AMENDMENT-6 analysis into a new folder (no model; scripts/rerun_launch_8.sh is the clean-rerun launcher used here), then its second implementation
environment/.venv/bin/python -B scripts/analyse_amendment6.py --out results/rerun-new/test-amendment-6
environment/.venv/bin/python -B validate/validate_amendment6.py --out "$(mktemp -d)/amendment-6-validation.json"
# AMENDMENT-5 scoring (about 1 hour per pass on an M4 Pro, about 10 GB; refuses to overwrite finished stages): scripts/amendment5_launch.sh
# site
cd website && npm ci && npm run build && npm run check && npm run preview
```

`validate/validate_seeding.py`, `validate/validate_crosscheck.py` and `validate/validate_amendment2.py` also read private files (the seeded claim texts, the audit sheet, the earlier audit marks), which are not released (see DATA_AND_LICENSES.md); the reruns rebuild the seeded texts from the public data, and both clean reruns here reproduced them byte for byte.

## Evidence labels

- Reproduction of three datasets and the seeded-error study: `actual local execution`, under a locally hash-sealed protocol (PROTOCOL.md, results/freeze.json) with four amendments: AMENDMENT-1.md for a crash at the last write (nothing rescored), AMENDMENT-2.md for the selection control, the local judge and four checks (results/freeze-amendment-2.json), and AMENDMENT-3.md for the within-document and entity-excluded analyses (results/freeze-amendment-3.json), AMENDMENT-4.md for the within-document gap on the full public release (results/freeze-amendment-4.json; scoring stopped unfinished, no result), AMENDMENT-5.md, which ran that design to a verdict in a new folder (results/freeze-amendment-5.json), and AMENDMENT-6.md, the threshold-free and within-document analyses of the kept score files (results/freeze-amendment-6.json).
- Validation scripts: `separately implemented local validation` (results/*-validation.json), including second implementations, written by the same producer, of the AMENDMENT-2 analysis (489 of 489 checks, 7 of 7 planted corruptions rejected) the AMENDMENT-3 analysis (1,159 of 1,159 checks, 7 of 7) the AMENDMENT-5 analysis (902 of 902 checks, 9 of 9) and the AMENDMENT-6 analysis (2,206 of 2,206 checks, 8 of 8).
- Fresh-environment reruns: `clean rerun`. The sealed run's 9,955 scores were equal (results/rerun.json); the AMENDMENT-2 steps' 1,875 scores, 200 judge verdicts and 1,379 analysis fields were equal (results/rerun-amendment-2.json); the AMENDMENT-3 analysis file was byte-identical (results/rerun-amendment-3.json), and so were the AMENDMENT-5 analysis file (results/rerun-amendment-5.json; analysis step only, the AMENDMENT-5 model scoring was not rerun) and the AMENDMENT-6 analysis file (results/rerun-amendment-6.json; AMENDMENT-6 has no scoring step). Each is one pair of runs on one laptop.
- Site: `locally QA checked` (qa/qa-report.json); [Public website](https://harsh-minicheck-error-study.dhruv249983.chatgpt.site).
- 10-dataset reproduction, a full scoring rerun of AMENDMENT-5, and a person's re-marking of the audit: `unrun`.

## Limits

- Three of the paper's ten datasets.
- Same datasets, not same documents: too few SOTA documents hold both arms (13, 15, 1) to match by document, and the descriptive within-document values move away from the dataset-level gaps, so those gaps are not confound-controlled. On the full public release (AMENDMENT-5) the AggreFact-CNN gap holds within documents and the AggreFact-XSum one is not settled; that release mixes older summarizers with SOTA ones, so it is not the SOTA population. Natural errors and seeded sources within one document come from different systems; no comparison matched by document and system group was run.
- Entity swaps: their validity is unresolved (39 and 42 of 50 by the two AI markers), and without them the WiCE interval includes 0.
- Selection: neither construction is clean. Accepted-only conditions on the checker's acceptance (62 of 111 supported claims on WiCE); unfiltered adds sources the checker already rejected. Reporting both is a sensitivity analysis; it neither bounds nor removes the effect of selection.
- The AUROC and matched-specificity values remove the operating point from the comparison of scores, but the seeded pool is still built from claims scored above 0.5; no standardisation of the pools by base score was run.
- Label noise in the natural arm (some label-0 claims may be supported) would lower natural recall and raise the gap; it was not measured.
- No benign, meaning-preserving edit arm was run, so seeded recall is not separated from the checker's response to any edit.
- WiCE counts partially supported claims as unsupported, so dataset setup and edit effect cannot be separated with three datasets.
- The validity audit was marked by two AI models; no person has checked it.
- Per-type Wilson intervals treat claims as independent and are too narrow.
- English text only; nothing here involves code.

## Licences and credits

Our code: MIT (LICENSE). MiniCheck code: Apache-2.0; MiniCheck-FT5 checkpoint: MIT; Qwen2.5-7B-Instruct (judge, not shipped): Apache-2.0; WiCE and AggreFact: see DATA_AND_LICENSES.md. Website kits and fonts: THIRD_PARTY_NOTICES.md.

An independent study of MiniCheck; not affiliated with or endorsed by its authors.

## Reading the saved reproduction records

`results/test/reproduction.json` is a truncated historical output from the initial attempt. It is retained with its original hash for provenance and is not valid JSON. Use [the completed amendment record](results/test-amendment-1/reproduction.json) for the reported reproduction values. The website reads the completed record.

## Running the scripts from this repository

The scripts import one helper module, prt.integrity (file hashes and run receipts), which is included in vendor/prt/. Run them from the repository root with PYTHONPATH=vendor, for example `PYTHONPATH=vendor python3 -B scripts/<script>.py`. Where a command above sets PYTHONPATH=../../toolkit, use PYTHONPATH=vendor instead.

## Publication copy

Read SOURCE_RELEASE_NOTES.md for omitted private audit inputs, publication metadata substitutions and the distinction between site projection checks and scientific reproduction.
