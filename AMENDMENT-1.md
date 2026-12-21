# AMENDMENT-1: analysis of the kept test scores after a crash at the last write

Written 2026-12-09, after the sealed test run ended and before any of its endpoints were read.

## What happened

The sealed command in PROTOCOL.md (Unrun), attempt 2, ran from 10:40 to 13:29 on 2026-12-09 (receipt results/test-receipt.json.gz, 10,019.8 s, exit code 1). It scored all 1,475 test claims and the seeded claims of edit seeds 0 to 4 (1,696 each) and wrote every score file to results/test/. It then crashed at `json.dump(repro, f, indent=1)` in scripts/run_test.py line 84 with "TypeError: Object of type bool is not JSON serializable": the `within` flags are numpy.bool_ values, which the json module rejects. results/test/reproduction.json holds the partial text written before the error, and results/test/summary.json was never written. The log is results/logs/run_test-attempt2.log.

## What changes

Only the last step: turning the kept score files into the reproduction table and the summary. A new script, scripts/analyse_amendment1.py, reads results/test/base-scores.jsonl and results/test/seeded-scores-s0.jsonl to s4.jsonl read-only, records their sha256 hashes, and calls the sealed `src/pipeline.analyse` with the same arguments the sealed runner used (n_boot 10,000, boot_seed equal to the edit seed). It casts numpy values to plain Python types before writing, and runs the five seeds in parallel processes (each is deterministic, so the numbers match a serial run). It also writes the signed difference from Table 2 next to each `within` flag, and the spread of the primary gap over seeds 0 to 4 (secondary 5).

Outputs go to a new directory, results/test-amendment-1/ (reproduction.json, summary.json, progress.jsonl). Nothing in results/test/ is edited or deleted, including the partial reproduction.json.

## What does not change

No claim is scored again. The cohort, edits, threshold, endpoints, decision rule, interval method and number of resamples are the sealed ones. The sealed files (results/freeze.json) are unchanged.

## Seal

This file and scripts/analyse_amendment1.py are sealed in results/freeze-amendment-1.json before the script runs; the script refuses to start if either seal is broken or the output directory exists.

## Command

`cd ../../toolkit && PRT_HEAVY_GB=2 python3 -m prt heavy -- ./environment/.venv/bin/python ./scripts/receipt.py ./results/test-amendment-1-receipt.json.gz -- ./environment/.venv/bin/python ./scripts/analyse_amendment1.py`

It goes through the heavy queue because the five 10,000-resample bootstraps took about 12 minutes per seed inside the sealed run.
