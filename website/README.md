# website

Single-page site for the study: per-dataset gaps and a case bench over the seed-0 score records. Vite 7 and TypeScript; page kit vendored from tasteskill 2.5.1 (see THIRD_PARTY_NOTICES.md).

- `build/project_data.py` writes `public/data.json` from claims.json and results/ (scores and row ids only, no claim or document text).
- `build/check_projection.py` compares every field of `dist/data.json` and every claim-tagged number in `dist/index.html` back to its source.
- `tools/check_case.py` checks a case exported from the bench against the score files: `python3 website/tools/check_case.py <exported.json>` from the package root. A case exported with the "Show edits of rejected claims" switch on carries `"includes_rejected_source": true`, and the checker then also reads results/test-amendment-2/seeded-rejected-scores-s0.jsonl.

```
npm ci
npm run build      # data projection, then vite build into dist/
npm run check      # projection check
npm run preview    # http://127.0.0.1:4173
```

`VITE_SITE_URL` (in `.env.production`, which `vite build` loads) sets the absolute URL for canonical, og:image and the sitemap; `SITE_BASE` sets the base path (default `./`). The page keeps `noindex`.
