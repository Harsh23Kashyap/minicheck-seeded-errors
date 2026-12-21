# FEASIBILITY

Checked 2026-12-09 on the laptop that runs the study.

## Tools

| Tool | Version | Install |
|---|---|---|
| macOS | Darwin 25.6.0, Apple M4 Pro, 14 cores, 48 GB | n/a |
| uv | 0.11.31 (Homebrew) | preinstalled |
| CPython | 3.12.13 (uv-managed) | `uv lock -p 3.12` |
| torch | 2.8.0 (MPS available: True) | `uv sync --frozen` |
| transformers / tokenizers / sentencepiece / safetensors | 4.56.2 / 0.22.2 / 0.2.0 / 0.6.2 | same |
| nltk | 3.9.2 with `punkt_tab` (zip sha256 e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106) | same |
| spaCy / en_core_web_sm | 3.8.7 / 3.8.0 (GitHub release wheel) | same |
| numpy / pandas / scipy / pytest | 2.2.6 / 2.3.3 / 1.16.3 / 8.4.2 | same |

Commands run:

```
cd environment
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv lock -p 3.12      # resolved 85 packages
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --frozen -p 3.12
```

Lockfiles: `environment/uv.lock` (sha256 e8505d268792fa102e3ecc58c72c680b70f81725bcf05d43b846398b3418e3a9), `environment/pyproject.toml` (sha256 13b5cc9e479f1453846bd20446103634794716b28ffc4ac6bd51a4f078ec5ce4). No npm packages and no release binaries are used.

## Pinned inputs

| Input | Revision | File and sha256 |
|---|---|---|
| MiniCheck-Flan-T5-Large | 96eafd01cee2d16cf81aaa2fb226b14f422a37b3 | pytorch_model.bin, 3,132,786,242 bytes, sha256 41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0 (Hub LFS record); downloaded to the shared cache on 2026-12-09 and the local file matches this sha256. Converted 2026-12-09 08:00 by `scripts/convert_weights.py`: model.safetensors, 3,395,861,592 bytes, sha256 bd72a771027ea375c6a47002fe1cb1c8b64120217b493f45db3003c03f24883e, 560 tensors, all float32, every tensor equal to the pickle (log: results/logs/convert.log). The file is larger than the pickle because the tied input embeddings are stored once per name. |
| AggreFact | f0654b245232cd724d5caa5db4950abfb12d795e | data/aggre_fact_sota.csv, 41084544be2303909cedd0fbea40f7322d5ac058d699179a6d80d43d76e5aba4 |
| WiCE | ddeb6c183665e2a20c5f03c5aa07f03888b9870f | data/entailment_retrieval/claim/dev.jsonl, 67531ca79bde4c81d3752fb69d9cb0d3d6763de5c3028f548b83ef053a6f8042; test.jsonl, 4c91b9e9590cfcd8f8a0f7288b5ff315af8ade946d7bf26f50fbd671bb86dbe8 |
| MiniCheck code (read, mechanism reimplemented) | b58b9fa69acbd1015ec970fa65dd752413a053d2 | minicheck/inference.py |

## Preflight

- Split sizes from the public originals: AggreFact-CNN test 559 (57 unsupported), val 459 (59); AggreFact-XSum test 558 (273), val 777 (383); WiCE test 358 (247), dev 349 (234). Table 11 gives 558, 558 and 358 test claims; the CNN count differs by one.
- Token ids: in the released tokenizer, id 3 is the piece "▁" (the first piece of the label string "0", tokenized [3, 632]) and id 209 is "▁1" (the label string "1"). The ids are not the words "no" and "yes" (150 and 4273). The upstream code comment ("3 for no support and 209 for support") is consistent with this; the scorer asserts it at load time.
- Seed applicability on the validation splits (gold-supported claims, before any scoring): AggreFact-CNN 400 claims gave number 279, date 121, entity 355, negation 296 edits; AggreFact-XSum 394 gave 71, 28, 306, 348; WiCE 115 gave 41, 48, 94, 57.
- Unit tests: 16 of 16 pass (`tests/`), including the runner's refusal to start without a seal, with a changed sealed file, or over an existing output directory.
- Disk: 41 GB free before the checkpoint download; shared cache 8.8 GB before, 18 GB cap. By 02:27 free disk had fallen to 6.8 GB (7.3 GB at 02:30), below the 10 GB floor of the shared heavy-job queue, so the safetensors conversion (`scripts/convert_weights.py`) and the development run did not start in this stage.
- Restart on 2026-12-09 at 07:54: free disk 159 GB. The first queued conversion was stopped in the queue (exit 143, log kept as results/logs/convert-attempt1-killed-in-queue.log) when the shared queue's admission rule changed from swap used to live free memory; the second attempt ran at 08:00 and passed.
- MPS timing (development slice, 2026-12-09): 1,585 base claims in 1,124 s and 1,600 seeded claims in 892 s, float32, 4 chunks per pass, peak footprint 8.5 GB measured with `footprint`. With 8 chunks per pass the process reached 22 GB, above the 16 GB cap, and was stopped (results/dev-attempt1/).
- The pickle copy (cache/models/lytang-MiniCheck-Flan-T5-Large-96eafd0/pickle-src/, 3.13 GB) is no longer needed now that model.safetensors loads. Deleting it was denied by the permission system on 2026-12-09, so it is still on disk; command for the owner: `rm -r ../../cache/models/lytang-MiniCheck-Flan-T5-Large-96eafd0/pickle-src`.
