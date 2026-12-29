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

## Link preview

`public/share.jpg` is a 1200 × 630 preview built from the same saved catch rates as the website. It shows the full three-dataset chart and labels the seeded edits as candidate errors. To refresh it with Playwright available, run `node website/tools/render_share.mjs` from the repository root. Set `PLAYWRIGHT_MODULE` to an absolute Playwright module path when it is supplied by a separate QA installation. The renderer does not run the study or change saved scores.
