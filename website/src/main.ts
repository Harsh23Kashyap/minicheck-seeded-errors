import "./base.css";
import { loadData, type StudyData } from "./data";
import { downloadJson } from "./export";
import { Playback, reducedMotion } from "./playback";
import { readPrefs, writePrefs } from "./prefs";

type Base = [string, number, string, number, number];
type Seeded = [string, number, string, number, string, number];
interface Data extends StudyData {
  threshold: number;
  datasets: string[];
  edits: string[];
  recall: Record<string, { n_unsupported: number; natural_recall: number; seeded_n: number; seeded_recall: number }>;
  base: Base[];
  seeded: Seeded[];
  rejected: Seeded[];
  sources: Record<string, string>;
}
interface Doc { ds: number; cluster: string; base: Base[]; seeded: Seeded[]; natural: Base[]; rejected: Seeded[] }
interface Prefs { ds: number; both: boolean; rej: boolean }
const REJ_KIND = "seeded error, rejected source";

const PREFS_KEY = "minicheck-seeding-bench";
const status = document.querySelector<HTMLElement>("#status")!;
const errorBox = document.querySelector<HTMLElement>("#error")!;
const app = document.querySelector<HTMLElement>("#app")!;
const detail = document.querySelector<HTMLElement>("#bench-detail")!;
const ICON_DOWNLOAD = '<svg class="lucide" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/></svg>';
const ICON_RETRY = '<svg class="lucide" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>';

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]!));
const pct = (x: number) => (100 * x).toFixed(1);
const count = (n: number) => n.toLocaleString("en-US");
const short = (cluster: string) => cluster.slice(0, 8);

let data: Data;
let docs: Doc[][] = [];
let prefs: Prefs = readPrefs<Prefs>(PREFS_KEY, { ds: 0, both: true, rej: false });
prefs.both = typeof prefs.both === "boolean" ? prefs.both : true;
prefs.rej = prefs.rej === true;
let rejStats: { n: number; caught: number }[] = [];
let current: Doc | null = null;
let playback: Playback | null = null;
let expanded = false;
// the default list length per width: six documents on a desktop, four on a tablet or a phone
const shownCount = () => (window.matchMedia("(max-width: 1023px)").matches ? 4 : 6);
const WORDS = ["", "one", "two", "three", "four", "five", "six"];

function index(d: Data): Doc[][] {
  const byDs: Map<string, Doc>[] = d.datasets.map(() => new Map());
  const get = (ds: number, cluster: string) => {
    let doc = byDs[ds].get(cluster);
    if (!doc) { doc = { ds, cluster, base: [], seeded: [], natural: [], rejected: [] }; byDs[ds].set(cluster, doc); }
    return doc;
  };
  for (const r of d.base) { const doc = get(r[1], r[2]); doc.base.push(r); if (r[3] === 0) doc.natural.push(r); }
  for (const r of d.seeded) get(r[1], r[2]).seeded.push(r);
  for (const r of d.rejected) get(r[1], r[2]).rejected.push(r);
  return byDs.map((m) => [...m.values()].sort((a, b) => a.cluster.localeCompare(b.cluster)));
}

const rejected = (score: number) => score <= data.threshold;
const visibleDocs = () => {
  const ds = Math.min(Math.max(prefs.ds | 0, 0), docs.length - 1);
  return prefs.both ? docs[ds].filter((d) => d.natural.length && (d.seeded.length || (prefs.rej && d.rejected.length))) : docs[ds];
};

function renderShell(): void {
  const options = data.datasets.map((name, i) => `<button type="button" data-ds="${i}" aria-pressed="${i === prefs.ds}">${esc(name)}</button>`).join("");
  app.innerHTML = `
    <div class="bench__pick ui ui-bench">
      <div class="seg" role="group" aria-labelledby="ds-label"><p class="seg__label" id="ds-label">Dataset</p>${options}</div>
      <div class="checks"><label class="check"><input type="checkbox" id="both"${prefs.both ? " checked" : ""}> Only documents with both error kinds</label>
      <label class="check"><input type="checkbox" id="rej"${prefs.rej ? " checked" : ""}> Show edits of rejected claims</label></div>
      <div class="row-play"><button class="btn btn--secondary" type="button" id="play">Play through these documents</button> <span id="playstate" class="t-small muted" aria-live="polite">stopped</span></div>
      <ul class="doclist" id="doclist" aria-label="Scored documents"></ul>
    </div>
    <div class="bench__view ui ui-bench">
      <h3 id="case-h">Document</h3>
      <div class="chart-region" role="region" aria-label="Score strip"><svg class="strip-svg" id="strip" viewBox="0 0 520 272" role="img" aria-labelledby="case-h strip-desc"><desc id="strip-desc"></desc></svg></div>
      <p class="compare" id="compare"></p>
    </div>`;
  app.querySelectorAll<HTMLButtonElement>("button[data-ds]").forEach((el) => el.addEventListener("click", () => { prefs.ds = Number(el.dataset.ds); save(); stopPlay(); markDs(); renderList(true); }));
  app.querySelector<HTMLInputElement>("#both")!.addEventListener("change", (e) => { prefs.both = (e.target as HTMLInputElement).checked; save(); stopPlay(); renderList(true); });
  app.querySelector<HTMLInputElement>("#rej")!.addEventListener("change", (e) => { prefs.rej = (e.target as HTMLInputElement).checked; save(); stopPlay(); renderList(false); });
  const play = app.querySelector<HTMLButtonElement>("#play")!;
  if (reducedMotion.matches) play.hidden = true;
  play.addEventListener("click", () => {
    if (!playback) return;
    if (play.dataset.state === "playing") { playback.pause(); return; }
    // Expand before starting so stepping past the preview never replaces a live timer.
    if (!expanded && visibleDocs().length > shownCount()) { expanded = true; renderList(false); }
    if (play.dataset.state === "done") playback.reset();
    playback.play();
  });
}

function markDs(): void {
  app.querySelectorAll<HTMLButtonElement>("button[data-ds]").forEach((el) => el.setAttribute("aria-pressed", String(Number(el.dataset.ds) === prefs.ds)));
}

function save(): void { writePrefs(PREFS_KEY, prefs); }

function stopPlay(): void { playback?.pause(); }

function renderList(selectFirst: boolean): void {
  playback?.dispose();
  const list = app.querySelector<HTMLUListElement>("#doclist")!;
  const rows = visibleDocs();
  if (!rows.length) {
    list.innerHTML = `<li class="empty"><p>No documents match this filter.</p><button class="link" type="button" id="show-all">Show every document in this dataset</button></li>`;
    list.querySelector("#show-all")!.addEventListener("click", () => { prefs.both = false; save(); app.querySelector<HTMLInputElement>("#both")!.checked = false; renderList(true); });
    current = null; renderCase(); return;
  }
  if (selectFirst) expanded = false;
  const SHOWN = shownCount();
  const shown = expanded ? rows : rows.slice(0, SHOWN);
  list.classList.toggle("doclist--open", expanded);
  list.innerHTML = shown.map((d, i) => `<li><button type="button" data-i="${i}" aria-pressed="false"><span>Document ${short(d.cluster)}</span><span class="meta">${d.natural.length} natural, ${d.seeded.length} seeded${prefs.rej && d.rejected.length ? `, ${d.rejected.length} from rejected` : ""}</span></button></li>`).join("")
    + (rows.length > SHOWN ? `<li class="doclist__more"><button class="link" type="button" id="more">${expanded ? `Show the first ${WORDS[SHOWN]} documents` : `Show all ${count(rows.length)} documents`}</button></li>` : "");
  list.querySelectorAll<HTMLButtonElement>("button[data-i]").forEach((b) => b.addEventListener("click", () => { stopPlay(); select(rows[Number(b.dataset.i)]); }));
  list.querySelector("#more")?.addEventListener("click", () => { expanded = !expanded; renderList(false); list.querySelector<HTMLButtonElement>(expanded ? "button[data-i]" : "#more")?.focus(); });
  playback = new Playback(rows.length, 1600, (i) => select(rows[i], false), (s) => {
    const play = app.querySelector<HTMLButtonElement>("#play")!;
    play.dataset.state = s;
    play.textContent = s === "playing" ? "Pause the play-through" : "Play through these documents";
    app.querySelector("#playstate")!.textContent = s === "playing" ? "playing" : s === "done" ? "done" : "paused";
  });
  if (selectFirst || !current || !rows.includes(current)) select(rows[0], false);
  else select(current, false);
}

function select(doc: Doc, focusList = true): void {
  current = doc;
  if (!expanded && visibleDocs().indexOf(doc) >= shownCount()) { expanded = true; renderList(false); return; }
  app.querySelectorAll<HTMLButtonElement>("#doclist button[data-i]").forEach((b) => {
    const on = visibleDocs()[Number(b.dataset.i)] === doc;
    b.setAttribute("aria-pressed", String(on));
    if (on && focusList) b.focus();
    if (on) keepInList(b);
  });
  renderCase();
}

// Scrolls the open document list so the chosen row shows. Never scrolls the page: scrollIntoView
// on the first selection moved the page down to the bench while it loaded.
function keepInList(b: HTMLElement): void {
  const l = b.closest<HTMLElement>(".doclist");
  if (!l || l.scrollHeight <= l.clientHeight) return;
  const lr = l.getBoundingClientRect(), br = b.getBoundingClientRect();
  if (br.top < lr.top) l.scrollTop -= lr.top - br.top;
  else if (br.bottom > lr.bottom) l.scrollTop += br.bottom - lr.bottom;
}

const phone = window.matchMedia("(max-width: 639px)");
const stripW = () => (phone.matches ? 360 : 520);

function strip(doc: Doc): string {
  const W = stripW(), L = phone.matches ? 8 : 40;
  const x = (s: number) => L + s * (W - 2 * L);
  const all = docs[doc.ds];
  const natAll = all.flatMap((d) => d.natural.map((r) => r[4]));
  const seedAll = all.flatMap((d) => d.seeded.map((r) => r[5]));
  const faint = (vals: number[], y: number, cls: string) => `<path class="${cls}" d="${vals.map((v) => `M${x(v).toFixed(1)} ${y - 12}v24`).join("")}"/>`;
  const sup = doc.base.filter((r) => r[3] === 1).map((r) => `<circle class="st-sup" cx="${x(r[4]).toFixed(1)}" cy="214" r="7"><title>Supported claim, score ${r[4].toFixed(3)}</title></circle>`).join("");
  const nat = doc.natural.map((r) => `<circle class="st-nat" cx="${x(r[4]).toFixed(1)}" cy="58" r="11"><title>Natural error, score ${r[4].toFixed(3)}</title></circle>`).join("");
  const seed = doc.seeded.map((r, i) => `<rect class="st-seed" x="${(x(r[5]) - 9).toFixed(1)}" y="${131 + (i % 2) * 6}" width="18" height="18" transform="rotate(45 ${x(r[5]).toFixed(1)} ${140 + (i % 2) * 6})"><title>Seeded ${data.edits[r[3]]} edit, score ${r[5].toFixed(3)}</title></rect>`).join("");
  const rej = prefs.rej ? doc.rejected.map((r, i) => { const j = i + doc.seeded.length; return `<rect class="st-seed st-seed--rej" x="${(x(r[5]) - 8).toFixed(1)}" y="${132 + (j % 2) * 6}" width="16" height="16" transform="rotate(45 ${x(r[5]).toFixed(1)} ${140 + (j % 2) * 6})"><title>Seeded ${data.edits[r[3]]} edit of a rejected claim, score ${r[5].toFixed(3)}</title></rect>`; }).join("") : "";
  return `<desc id="strip-desc">Scores from 0 to 1 for this document's claims, over every natural and seeded error of the dataset. The checker rejects a claim at or below 0.5.${prefs.rej ? " Hollow diamonds are edits of claims the checker had already rejected." : ""}</desc>
    <text class="st-label" x="${L}" y="22">Natural errors</text>${faint(natAll, 58, "st-faint-nat")}${nat}
    <text class="st-label" x="${L}" y="104">Seeded errors</text>${faint(seedAll, 140, "st-faint-seed")}${seed}${rej}
    <text class="st-label" x="${L}" y="186">Supported claims</text>${sup}
    <line class="st-axis" x1="${L}" y1="238" x2="${W - L}" y2="238"/>
    <line class="st-thr" x1="${x(0.5)}" y1="8" x2="${x(0.5)}" y2="238"/>
    <text class="st-tick" x="${L}" y="262">0, rejected</text><text class="st-tick" x="${x(0.5)}" y="262" text-anchor="middle">0.5</text><text class="st-tick" x="${W - L}" y="262" text-anchor="end">1, accepted</text>`;
}

function compareChart(sel: number): string {
  const ph = phone.matches, rej = prefs.rej;
  const W = ph ? 360 : 620, L = ph ? 0 : 150, R = W - 70;
  const x = (v: number) => L + v * (R - L);
  const step = (ph ? 86 : 72) + (rej ? 20 : 0);
  const bar = (cls: string, y: number, v: number) => (cls === "mb-rej"
    ? `<rect class="mb-rej" x="${L + 1}" y="${y + 1}" width="${Math.max(x(v) - L - 2, 0).toFixed(1)}" height="12"/>`
    : `<rect class="${cls}" x="${L}" y="${y}" width="${(x(v) - L).toFixed(1)}" height="14"/>`)
    + `<text class="gx-val" x="${(x(v) + 8).toFixed(1)}" y="${y + 12}">${pct(v)}%</text>`;
  const rows = data.datasets.map((name, i) => {
    const r = data.recall[name], y = 40 + i * step, cls = i === sel ? "gx-name cmp-sel" : "gx-name gx-sum";
    const by = ph ? y + 10 : y - 14;
    return `<text class="${cls}" x="0" y="${y}">${esc(name)}</text>` + bar("mb-true", by, r.natural_recall) + bar("mb-est", by + 20, r.seeded_recall)
      + (rej ? bar("mb-rej", by + 40, rejStats[i].caught / rejStats[i].n) : "");
  }).join("");
  const top = 40 + (data.datasets.length - 1) * step + (ph ? 10 : -14) + (rej ? 54 : 34) + 32;
  const items: [string, string][] = [["mb-true", "Natural errors caught"], ["mb-est", "Seeded errors caught"], ...(rej ? [["mb-rej", "Edits of rejected claims caught"] as [string, string]] : [])];
  const perRow = ph ? 1 : 2;
  const legend = items.map(([cls, label], k) => {
    const lx = (k % perRow) * 210, ly = top + 14 + Math.floor(k / perRow) * 24;
    const key = cls === "mb-rej" ? `<rect class="mb-rej" x="${lx + 1}" y="${ly - 11}" width="14" height="12"/>` : `<rect class="${cls}" x="${lx}" y="${ly - 12}" width="16" height="14"/>`;
    return key + `<text class="gx-n" x="${lx + 24}" y="${ly}">${label}</text>`;
  }).join("");
  const H = top + Math.ceil(items.length / perRow) * 24 + 4;
  return `<svg class="compare-svg${rej ? " compare-svg--rej" : ""}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMinYMin meet" role="img" aria-label="Share of natural and seeded errors the checker caught in each dataset${rej ? ", and of edits of claims it had rejected" : ""}, the chosen dataset marked.">${rows}<g class="sv-legend">${legend}</g></svg>`;
}

function verdict(score: number, isError: boolean): string {
  if (!isError) return rejected(score) ? "rejected" : "accepted";
  return rejected(score) ? '<span class="verdict--caught">caught</span>' : "missed";
}

function caseRecords(doc: Doc) {
  return [
    ...doc.base.map((r) => ({ uid: r[0], kind: r[3] === 0 ? "natural error" : "supported claim", edit: null as string | null, score: r[4], decision: rejected(r[4]) ? "rejected" : "accepted" })),
    ...doc.seeded.map((r) => ({ uid: r[0], kind: "seeded error", edit: data.edits[r[3]], score: r[5], decision: rejected(r[5]) ? "rejected" : "accepted" })),
    ...(prefs.rej ? doc.rejected : []).map((r) => ({ uid: r[0], kind: REJ_KIND, edit: data.edits[r[3]], score: r[5], decision: rejected(r[5]) ? "rejected" : "accepted" })),
  ];
}
const kindLabel = (kind: string) => (kind === REJ_KIND ? "seeded error of a rejected claim" : kind);

function renderCase(): void {
  const head = app.querySelector("#case-h")!;
  const svg = app.querySelector<SVGSVGElement>("#strip")!;
  const compare = app.querySelector("#compare")!;
  if (!current) {
    head.textContent = "No document selected";
    svg.innerHTML = '<desc id="strip-desc">No document selected.</desc>';
    compare.textContent = "Choose another dataset or show every document.";
    detail.innerHTML = "";
    return;
  }
  const doc = current;
  const name = data.datasets[doc.ds];
  const natCaught = doc.natural.filter((r) => rejected(r[4])).length;
  const seedCaught = doc.seeded.filter((r) => rejected(r[5])).length;
  const rejShown = prefs.rej ? doc.rejected : [];
  const rejCaught = rejShown.filter((r) => rejected(r[5])).length;
  const rs = rejStats[doc.ds];
  const all = data.recall[name];
  const natAll = Math.round(all.natural_recall * all.n_unsupported);
  const seedAll = Math.round(all.seeded_recall * all.seeded_n);
  head.textContent = `${name}, document ${short(doc.cluster)}`;
  svg.setAttribute("viewBox", `0 0 ${stripW()} 272`);
  svg.innerHTML = strip(doc);
  const parts: string[] = [];
  if (doc.natural.length) parts.push(`${natCaught} of ${doc.natural.length} natural ${doc.natural.length === 1 ? "error" : "errors"}`);
  if (doc.seeded.length) parts.push(`${seedCaught} of ${doc.seeded.length} seeded ${doc.seeded.length === 1 ? "edit" : "edits"}`);
  if (rejShown.length) parts.push(`${rejCaught} of ${rejShown.length} ${rejShown.length === 1 ? "edit" : "edits"} of rejected claims`);
  compare.innerHTML = `In this document the checker caught ${parts.length ? parts.join(" and ") : "no errors: it holds supported claims only"}. Across ${esc(name)} it caught ${count(natAll)} of ${count(all.n_unsupported)} natural errors (${pct(all.natural_recall)}%) and ${count(seedAll)} of ${count(all.seeded_n)} seeded errors (${pct(all.seeded_recall)}%).${prefs.rej ? ` It caught ${pct(rs.caught / rs.n)}% of the ${count(rs.n)} edits of claims it had rejected.` : ""}`;

  const rows = caseRecords(doc).map((r) => `<tr><td>${kindLabel(r.kind)}${r.edit ? `, ${r.edit}` : ""}</td><td class="uid">${esc(r.uid)}</td><td class="num">${r.score.toFixed(3)}</td><td>${verdict(r.score, r.kind !== "supported claim")}</td></tr>`).join("");
  detail.innerHTML = `
    <div class="grid grid--top fill-down bench-foot">
      <div class="span-6 table-wrap ui ui-bench bench-table" role="region" aria-label="Scored claims in this document" tabindex="0">
        <table class="cases"><caption>Every scored claim in ${esc(name)} document ${short(doc.cluster)}</caption>
          <thead><tr><th scope="col">Claim</th><th scope="col">Record id</th><th scope="col" class="num">Score</th><th scope="col">Result</th></tr></thead>
          <tbody>${rows}</tbody></table>
        ${compareChart(doc.ds)}
        <p class="t-small muted">Claim and document text is not shown: the AggreFact release has no licence, so the bench publishes ids, labels and scores only.</p>
      </div>
      <div class="span-5 start-8 export figure">
        <h3>Download this case as JSON</h3>
        <p>The file carries the records above, the data hash and claim ids ${prefs.rej ? "C2, C3, C17 and C18" : "C2 and C3"}. The bundled checker rereads every score from the sealed score files.</p>
        <button class="btn btn--primary" type="button" id="export">${ICON_DOWNLOAD}Download this case</button>
        <p><code>python3 website/tools/check_case.py minicheck-case.json</code></p>
        <p class="t-small muted">Data ${data.data_sha256.slice(0, 12)}, version ${esc(data.package_version)}</p>
        <p class="export__done" id="export-done" role="status" aria-live="polite"></p>
      </div>
    </div>`;
  detail.querySelector("#export")!.addEventListener("click", () => {
    const records = caseRecords(doc);
    const counts: Record<string, number> = { natural_caught: natCaught, natural_n: doc.natural.length, seeded_caught: seedCaught, seeded_n: doc.seeded.length };
    if (prefs.rej) Object.assign(counts, { rejected_source_caught: rejCaught, rejected_source_n: rejShown.length });
    downloadJson(`minicheck-case-${name.toLowerCase()}-${short(doc.cluster)}${prefs.rej ? "-with-rejected" : ""}.json`, {
      case: { dataset: name, cluster: doc.cluster, threshold: data.threshold, includes_rejected_source: prefs.rej, records },
      counts,
      source_files: data.sources,
    }, data, prefs.rej ? ["C2", "C3", "C17", "C18"] : ["C2", "C3"]);
    detail.querySelector("#export-done")!.textContent = "Downloaded. Run the checker on the file to confirm it.";
  });
}

function openCase(ds: number, cluster: string): void {
  stopPlay();
  prefs.ds = ds; prefs.both = true; save();
  markDs();
  app.querySelector<HTMLInputElement>("#both")!.checked = true;
  renderList(false);
  const doc = visibleDocs().find((d) => d.cluster === cluster);
  if (doc) select(doc, false);
}

function render(d: StudyData): void {
  data = d as Data;
  docs = index(data);
  rejStats = data.datasets.map((_, i) => {
    const rs = data.rejected.filter((r) => r[1] === i);
    return { n: rs.length, caught: rs.filter((r) => rejected(r[5])).length };
  });
  if (!(Number.isInteger(prefs.ds) && prefs.ds >= 0 && prefs.ds < docs.length)) prefs.ds = 0;
  renderShell();
  renderList(true);
}

function showError(): void {
  errorBox.innerHTML = `<p>The saved scores could not be loaded. Check your connection and try again.</p><button class="btn btn--secondary" id="retry" type="button">${ICON_RETRY}Retry</button>`;
  errorBox.querySelector("#retry")!.addEventListener("click", () => void start());
}

async function start(): Promise<void> {
  status.setAttribute("aria-busy", "true");
  status.textContent = "Loading the saved scores";
  errorBox.innerHTML = "";
  try {
    const loaded = await loadData();
    render(loaded);
    app.setAttribute("data-ready", "");
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
  } catch {
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
    showError();
  }
}

document.querySelectorAll<HTMLAnchorElement>("[data-open-case]").forEach((a) => a.addEventListener("click", () => {
  const [ds, cluster] = (a.dataset.openCase ?? "").split(":");
  if (data) openCase(Number(ds), cluster);
}));
phone.addEventListener("change", () => { if (data && current) renderCase(); });
// The bench sits far below the first screen: its 285 KB of scores are fetched once the page has
// loaded and the hero has finished its entrance (3 s at most), so they never compete with the first screen.
function afterFirstScreen(run: () => void): void {
  // the hero lead's last entrance frame paints just after is-entered is set, so the fetch waits 500 ms more:
  // started earlier, the 330 KB file counts toward the lead's paint in Lighthouse's simulated mobile load
  const later = () => requestAnimationFrame(() => setTimeout(run, 500));
  const go = () => {
    if (document.readyState === "complete") later();
    else window.addEventListener("load", later, { once: true });
  };
  const hero = document.querySelector(".hero[data-enter]");
  if (!hero || hero.classList.contains("is-entered")) { go(); return; }
  const mo = new MutationObserver(() => {
    if (!hero.classList.contains("is-entered")) return;
    mo.disconnect(); clearTimeout(cap); go();
  });
  mo.observe(hero, { attributes: true, attributeFilter: ["class"] });
  const cap = setTimeout(() => { mo.disconnect(); go(); }, 3000);
}
afterFirstScreen(() => void start());
