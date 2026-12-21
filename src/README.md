# src

The sealed study code (hashes in results/freeze.json; never edit these files, a change breaks the seal).

- `data.py`: loads AggreFact-CNN, AggreFact-XSum and WiCE from their public originals into one record format.
- `scorer.py`: MiniCheck-Flan-T5-Large scoring, reimplemented from the released minicheck/inference.py (Apache-2.0, commit b58b9fa) with the same chunking, prompt and token ids.
- `seed.py`: the four deterministic edits (number change, date shift, same-document entity swap, negation).
- `stats.py`: balanced accuracy, Wilson intervals, the document-cluster bootstrap and the error-seeding estimator.
- `pipeline.py`: the score, seed and analyse steps shared by the development and test runs.

Run through `scripts/run_test.py` or `scripts/rerun_clean.py` with `environment/.venv/bin/python`; setup in `environment/README.md`.
