# Environment setup on a fresh machine

Tested on macOS 26 (Darwin 25.6), Apple M4 Pro, 48 GB, uv 0.11.31, CPython 3.12.13. No account, token or Docker is needed.

1. Python environment (pins in `pyproject.toml`, exact resolution in `uv.lock`, 85 packages):

   ```
   cd environment
   UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --frozen -p 3.12
   ```

   The spaCy model `en_core_web_sm` 3.8.0 comes from its GitHub release wheel, pinned by URL and hash in `uv.lock`.

2. NLTK sentence splitter: `punkt_tab` (English) under `$PRT_CACHE/nltk_data/tokenizers/punkt_tab`. Download once with
   `.venv/bin/python -c "import nltk; nltk.download('punkt_tab', download_dir='<cache>/nltk_data')"` and record its sha256.

3. Checkpoint (3.13 GB, kept outside the package in the shared cache):

   ```
   R=https://huggingface.co/lytang/MiniCheck-Flan-T5-Large/resolve/96eafd01cee2d16cf81aaa2fb226b14f422a37b3
   for f in config.json generation_config.json special_tokens_map.json spiece.model tokenizer.json tokenizer_config.json added_tokens.json; do curl -sSfL -o $f $R/$f; done
   curl -sSfL -o pickle-src/pytorch_model.bin $R/pytorch_model.bin
   .venv/bin/python ../scripts/convert_weights.py <model_dir>
   ```

   `convert_weights.py` checks the pickle sha256, loads it with `torch.load(weights_only=True)`, writes `model.safetensors`, and checks every tensor for equal dtype, shape and values. Delete the pickle afterwards. Set `MINICHECK_DIR` if the model directory is elsewhere.

4. Data (public originals, shallow clones under `$PRT_CACHE/src/`):

   ```
   git clone --depth 1 https://github.com/Liyan06/AggreFact Liyan06__AggreFact
   git clone --depth 1 https://github.com/ryokamoi/wice ryokamoi__wice
   ```

   Expected commits and file hashes are listed in FEASIBILITY.md. AggreFact has no licence file, so its texts stay in the cache and only scores and row ids enter the package.

5. Tests: `.venv/bin/python -m pytest -q tests` from the package root.

6. Validation environment, used only by `validate/validate_crosscheck.py` (scikit-learn 1.7.2 with numpy 2.2.6, pandas 2.3.3 and scipy 1.16.3; 11 packages in `validate/uv.lock`):

   ```
   cd environment/validate
   UV_PROJECT_ENVIRONMENT=$PWD/../.venv-validate uv sync --frozen -p 3.12
   ```

7. Clean rerun: `scripts/rerun_launch_2.sh` builds `environment/.venv-rerun-2` from the same `uv.lock` with `uv sync --frozen --no-cache` before it scores anything.
