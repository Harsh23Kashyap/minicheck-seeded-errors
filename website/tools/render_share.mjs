// Render the link preview from the same saved values as the website.
// Usage: PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs node website/tools/render_share.mjs
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const data = JSON.parse(await fs.readFile(path.join(root, 'public/data.json'), 'utf8'));
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const escape = text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;');
const x = value => 190 + (value - .4) / .6 * 370;
const rows = data.datasets.map((name, i) => {
  const r = data.recall[name], y = 88 + i * 100;
  const gap = data.gaps[name].gap * 100;
  return `<g><text x="0" y="${y - 30}" font-size="23" font-weight="600">${escape(name)}</text>
    <text x="0" y="${y - 4}" font-size="17" fill="#2f3b45">${r.n_unsupported} natural errors</text>
    <line x1="${x(r.natural_recall)}" y1="${y}" x2="${x(r.seeded_recall)}" y2="${y}" stroke="#5f7384" stroke-width="3"/>
    <circle cx="${x(r.natural_recall)}" cy="${y}" r="8" fill="#c3d7e5" stroke="#1b2228" stroke-width="3"/>
    <circle cx="${x(r.seeded_recall)}" cy="${y}" r="8" fill="#0e3d06"/>
    <text x="600" y="${y - 24}" text-anchor="end" font-size="22" font-weight="600">${gap > 0 ? '+' : ''}${gap.toFixed(1)} pp</text></g>`;
}).join('');
const ticks = [.4, .6, .8, 1].map(v => `<line x1="${x(v)}" x2="${x(v)}" y1="30" y2="312" stroke="#1b2228" opacity=".12"/><text x="${x(v)}" y="345" text-anchor="middle" font-size="17">${Math.round(v * 100)}%</text>`).join('');
const html = `<!doctype html><html lang="en"><meta charset="utf-8"><title>MiniCheck study link preview</title><style>
*{box-sizing:border-box}body{margin:0;width:1200px;height:630px;background:#c3d7e5;color:#1b2228;font-family:Arial,sans-serif;padding:48px 52px}header{font-size:22px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #8499a8;padding-bottom:20px}header span:last-child{font-size:18px;color:#2f3b45}.layout{display:grid;grid-template-columns:420px 1fr;gap:40px;margin-top:42px}h1{font:500 54px/1.08 Georgia,serif;letter-spacing:-1.5px;margin:0 0 28px}p{font-size:22px;line-height:1.45;margin:0;max-width:29ch}.note{font-size:17px;color:#2f3b45;margin-top:24px}.plot{width:100%;height:auto;display:block;overflow:visible}.legend{display:flex;gap:26px;align-items:center;margin-top:12px;font-size:18px}.key{display:inline-block;width:14px;height:14px;border:3px solid #1b2228;border-radius:50%;margin-right:7px;vertical-align:-2px}.key.seed{background:#0e3d06;border-color:#0e3d06}footer{position:absolute;left:52px;right:52px;bottom:30px;font-size:17px;color:#2f3b45;border-top:1px solid #8499a8;padding-top:16px}
</style><header><span>Seeded errors / MiniCheck</span><span>Saved results · Interactive study</span></header><main class="layout"><section><h1>Do seeded errors reflect natural errors?</h1><p>The catch rate differs by dataset. A seeded rate can misstate the real one in either direction.</p><p class="note">At the 0.5 cutoff. Seeded edits are candidate errors, not human-verified labels.</p></section><section><svg class="plot" viewBox="0 0 610 360" role="img" aria-label="Natural and seeded error recall by dataset">${ticks}${rows}</svg><div class="legend"><span><i class="key"></i>Natural errors</span><span><i class="key seed"></i>Seeded edits</span></div></section></main><footer>Share of errors caught · pp = percentage-point gap, seeded minus natural · Full intervals and limits on the website</footer></html>`;
const browser = await chromium.launch({channel:'chrome',headless:true});
try {
  const page = await browser.newPage({viewport:{width:1200,height:630},deviceScaleFactor:1});
  await page.setContent(html);await page.evaluate(() => document.fonts.ready);
  const clipped = await page.locator('h1,p,svg text,.legend,footer').evaluateAll(nodes => nodes.map(el => ({tag:el.tagName,text:el.textContent.trim(),r:el.getBoundingClientRect().toJSON()})).filter(({r})=>r.x<0||r.y<0||r.right>1200||r.bottom>630));
  if(clipped.length)throw Error(JSON.stringify(clipped));
  await page.screenshot({path:path.join(root,'public/share.jpg'),type:'jpeg',quality:92});
} finally {await browser.close();}
console.log('Wrote public/share.jpg from saved website data.');
