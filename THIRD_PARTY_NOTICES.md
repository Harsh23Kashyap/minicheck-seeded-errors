# Third-party notices

Website kits and fonts, research code dependencies, the model and the data. Licences of datasets and Python packages in more detail: DATA_AND_LICENSES.md.

## Website

| Component | Where | Source | Licence |
|---|---|---|---|
| tasteskill 2.5.1 page kit: system.css, cards.css, motion.css, layout.css | website/vendor/taste/ | https://github.com/leonxlnx/taste-skill (vendored copy, unedited) | MIT, Copyright (c) 2026 Leonxlnx; full text in website/public/kit/LICENSE.txt |
| tasteskill 2.5.1 scripts: system.js, motion.js, moments.js, lib.js, word-highlight | website/public/kit/ | same as above, unedited | MIT, as above |
| Zilla Slab 400 and 500 | @fontsource/zilla-slab, bundled into website/dist/assets | Mozilla Foundation, through Fontsource | SIL Open Font License 1.1 (package LICENSE read) |
| Rethink Sans, variable weight | @fontsource-variable/rethink-sans, bundled into website/dist/assets | The Rethink Sans Project Authors, through Fontsource | SIL Open Font License 1.1 (package LICENSE read) |
| Lucide icons: download, refresh-cw, file-check | inlined in website/src/main.ts and website/index.html | lucide-static 1.68.0 through the /ui icon.py tool | ISC |
| unslop design review method (GUIDE.md, signs.md, tokens.md) | used to write website/UNSLOP_REVIEW.md; no file copied | Damir Sokolovsky, https://github.com/heydamir/unslop | CC BY 4.0 |
| Vite 7, TypeScript 5 | build tools only, not shipped | npm | MIT, Apache-2.0 |

Verbatim vendored files (unedited, listed in deployment/THIRD_PARTY_FILES.txt):

- website/vendor/taste/system.css
- website/vendor/taste/cards.css
- website/public/kit/motion/motion.css
- website/vendor/taste/layout.css
- website/public/kit/system.js
- website/public/kit/motion/motion.js
- website/public/kit/moments/moments.js
- website/public/kit/moments/lib.js
- website/public/kit/moments/word-highlight/moment.js
- website/public/kit/moments/word-highlight/moment.css

## Research code

| Component | Use | Source | Licence |
|---|---|---|---|
| MiniCheck inference code | Reimplemented in src/scorer.py (no file copied); the upstream code is run from a separate clone by validate/upstream_rescore.py | https://github.com/Liyan06/MiniCheck, commit b58b9fa | Apache-2.0, Copyright the MiniCheck authors |
| MiniCheck-Flan-T5-Large checkpoint | Scored every claim; not redistributed | https://huggingface.co/lytang/MiniCheck-Flan-T5-Large, revision 96eafd01 | MIT |
| PyTorch, Transformers, tokenizers, safetensors, sentencepiece, spaCy and en_core_web_sm, NLTK, numpy, pandas, scipy, scikit-learn, pytest | Installed from environment/uv.lock and environment/validate/uv.lock; not vendored | PyPI and the spaCy model release | BSD-3-Clause, Apache-2.0, MIT and BSD as listed in DATA_AND_LICENSES.md |

## Data

| Dataset | Licence | What is released |
|---|---|---|
| AggreFact (CNN and XSum SOTA sets), https://github.com/Liyan06/AggreFact | No licence file | Scores, labels and row ids only |
| WiCE, https://github.com/ryokamoi/wice | Annotations ODC-BY; Wikipedia text CC BY-SA; code MIT | Scores, labels and row ids only |
