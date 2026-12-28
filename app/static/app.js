/* Flood-mapping presentation site. Vanilla JS, no external requests.
 * Data: assets/*.json (python -m app.build_assets) and the live /api routes (app/server.py).
 * Text from data files is always inserted with textContent, never innerHTML. */
"use strict";

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";

// ------------------------------------------------------------------ languages (i18n/<lang>.json; Indonesian by default)
// UI text goes through _t(english, {vars}); text from assets and the server through _tx(english).
// English is the key, so the English page is the text in the code; other languages are looked up.
const LANGS = ["id", "en"];
const I18N = { lang: "id", ui: {}, html: {}, attr: {}, data: {}, patterns: [] };
function _t(s, vars) {
  const out = (I18N.lang !== "en" && I18N.ui[s]) || s;
  return vars ? out.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m)) : out;
}
function _tx(s) {
  if (s == null || I18N.lang === "en" || typeof s !== "string") return s;
  if (I18N.data[s]) return I18N.data[s];
  for (const [re, out] of I18N.patterns) { const m = re.exec(s); if (m) return out.replace(/\$(\d)/g, (x, i) => m[+i] ?? ""); }
  return s;
}
const isID = () => I18N.lang === "id";
const dec = (str) => (isID() ? String(str).replace(".", ",") : String(str));
const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : dec(Number(x).toFixed(d)));
const pct = (x, d = 0) => (x == null ? "–" : `${dec((100 * x).toFixed(d))}%`);
const num = (x, d = 0) => (x == null ? "–" : Number(x).toLocaleString(isID() ? "id-ID" : "en-GB", { maximumFractionDigits: d, minimumFractionDigits: d }));
const km2 = (x, d = 1) => (x == null ? "–" : `${num(x, d)} km²`);
const MONTHS_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"];
const months = () => (isID() ? MONTHS_ID : MONTHS_EN);
const dayLabel = (iso) => { const d = new Date(iso + "T00:00:00Z"); return `${d.getUTCDate()} ${months()[d.getUTCMonth()]}`; };

async function loadI18n() {
  let lang = "id";
  try { lang = localStorage.getItem("lang") || "id"; } catch { /* storage blocked */ }
  if (!LANGS.includes(lang)) lang = "id";
  I18N.lang = lang;
  document.documentElement.lang = lang;
  if (lang !== "en") {
    const d = await fetch(`i18n/${lang}.json`).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    I18N.ui = d.ui || {}; I18N.html = d.html || {}; I18N.attr = d.attr || {}; I18N.data = d.data || {};
    I18N.patterns = (d.patterns || []).map(([re, out]) => [new RegExp(re), out]);
    // static page text: our own translation files, so innerHTML is safe here (data files still use textContent)
    document.querySelectorAll("[data-i18n]").forEach((e) => { const v = I18N.html[e.dataset.i18n]; if (v != null) e.innerHTML = v; });
    document.querySelectorAll("[data-i18n-attr]").forEach((e) => {
      e.dataset.i18nAttr.split(";").forEach((pair) => { const [a, k] = pair.split("="); if (I18N.attr[k] != null) e.setAttribute(a, I18N.attr[k]); });
    });
    document.title = _t(document.title);
  }
  document.querySelectorAll("#lang-switch button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
    b.onclick = () => {
      if (b.dataset.lang === I18N.lang) return;
      try { localStorage.setItem("lang", b.dataset.lang); } catch { /* storage blocked: this visit only */ }
      location.reload();   // reloads the page only; the model server keeps running
    };
  });
}

function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) throw new Error((body && body.detail) || `${r.status} ${r.statusText}`);
  return body;
}
// one-sentence explanations of technical terms, shown as tooltips (span.term[data-term] and table headers)
const TERMS_EN = {
  iou: "IoU: the overlap between predicted and true water, divided by their union. 1 = perfect, 0 = no overlap.",
  auc: "AUC: how well the map ranks flooded places above dry ones. 0.5 = guessing, 1 = perfect.",
  ap: "AP (average precision): how many of the top-ranked places really flooded, averaged over the ranking. A random map scores the flooded share.",
  top20: "Watch zone = the 20% of the area the model rates most at risk. A random pick would hold only 20% of the flooding.",
  seed: "Seed: the random start of a training run. We train each CNN 3 times with different seeds and average them.",
  ensemble: "Ensemble: the average of the CNN's and the logistic regression's rankings (50/50).",
  loro: "LORO (leave one region out): each area is scored by a model trained on the other areas, never on that area itself.",
  hand: "HAND (height above nearest drainage): how high a place lies above the nearest river. Low HAND floods more easily.",
  nodata: "NoData: pixels with no image or no label. They are left out of training and scoring.",
  db: "dB (decibel): the radar brightness on a log scale. Calm water reflects little, so it is dark (very negative dB).",
  precision: "Precision: of everything the model marked as water, the share that really is water.",
  recall: "Recall: of all the real water, the share the model found.",
};
const TERMS = new Proxy(TERMS_EN, { get: (o, k) => (k in o ? _t(o[k]) : undefined) });
const TERM_HEADERS = { AUC: "auc", AP: "ap", "In top 20%": "top20", "Top 20%": "top20", "Flooding in the watch zone": "top20", "Test IoU": "iou", "Valid IoU": "iou",
  IoU: "iou", "Wave 1 AUC": "auc", "Wave 2 AUC": "auc", "Wave 2 AP": "ap" };
function termSpan(text, key) { const sp = el("span", { class: "term", tabindex: "0", title: TERMS[key] }, text); return sp; }
function applyTerms(root = document) {
  root.querySelectorAll(".term[data-term]").forEach((e) => { e.title = TERMS[e.dataset.term] || ""; e.tabIndex = 0; });
}
// term explanations as a small bubble on hover, focus or tap (the title attribute alone does nothing on a phone)
function setupTermPopover() {
  const pop = el("div", { class: "term-pop hidden", role: "tooltip" });
  document.body.appendChild(pop);
  let cur = null;
  const show = (t) => {
    const text = t.title || t.dataset.tip;
    if (!text) return;
    if (t.title) { t.dataset.tip = t.title; t.removeAttribute("title"); }   // keep the browser's own tooltip from doubling it
    cur = t; pop.textContent = text; pop.classList.remove("hidden");
    const r = t.getBoundingClientRect(), w = Math.min(300, window.innerWidth - 16);
    pop.style.maxWidth = `${w}px`;
    const left = Math.max(8, Math.min(window.innerWidth - pop.offsetWidth - 8, r.left + r.width / 2 - pop.offsetWidth / 2));
    const above = r.top - pop.offsetHeight - 8;
    pop.style.left = `${left + scrollX}px`;
    pop.style.top = `${(above > 8 ? above : r.bottom + 8) + scrollY}px`;
  };
  const hide = () => { cur = null; pop.classList.add("hidden"); };
  const termOf = (e) => e.target.closest && e.target.closest(".term");
  document.addEventListener("mouseover", (e) => { const t = termOf(e); if (t && t !== cur) show(t); else if (!t && cur) hide(); });
  document.addEventListener("focusin", (e) => { const t = termOf(e); if (t) show(t); });
  document.addEventListener("focusout", (e) => { if (termOf(e)) hide(); });
  document.addEventListener("click", (e) => { const t = termOf(e); if (t) { if (t === cur) hide(); else show(t); } else hide(); });
  window.addEventListener("scroll", hide, { passive: true });
}

// ------------------------------------------------------------------ pages (#beranda, #deteksi, #prediksi, #cara-kerja)
const PAGES = ["beranda", "deteksi", "prediksi", "cara-kerja"];
const OLD_PAGES = { "studi-kasus": ["deteksi", "nyata"], metode: ["cara-kerja", null] };   // the five-page site's hashes
function openDetails(t) { for (let d = t?.parentElement?.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true; }
function pageOf(hash) {
  const id = decodeURIComponent((hash || "").replace(/^#/, ""));
  if (!id || id === "top") return { page: "beranda", target: null };
  if (PAGES.includes(id)) return { page: id, target: null };
  if (OLD_PAGES[id]) return { page: OLD_PAGES[id][0], target: OLD_PAGES[id][1] ? document.getElementById(OLD_PAGES[id][1]) : null };
  const t = document.getElementById(id);               // an old in-page anchor (#results, #region, …): open its page
  const p = t && t.closest(".page");
  return p ? { page: p.dataset.page, target: t } : { page: "beranda", target: null };
}
function showPage(page, target = null, smooth = false) {
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.dataset.page === page));
  document.querySelectorAll("#main-nav a").forEach((a) => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  $("topbar").classList.remove("open");
  $("menu-btn").setAttribute("aria-expanded", "false");
  if (target) openDetails(target);
  window.dispatchEvent(new Event("resize"));          // the map viewer measures itself; it was hidden until now
  if (target) requestAnimationFrame(() => target.scrollIntoView({ behavior: smooth ? "smooth" : "auto" }));
  else window.scrollTo({ top: 0 });
}
function setupPages() {
  const route = () => { const { page, target } = pageOf(location.hash); showPage(page, target); };
  window.addEventListener("hashchange", route);
  // charts and the map viewer measure themselves: tell them when a closed <details> opens
  document.addEventListener("toggle", (e) => { if (e.target.open) window.dispatchEvent(new Event("resize")); }, true);
  $("menu-btn").onclick = () => {
    const open = $("topbar").classList.toggle("open");
    $("menu-btn").setAttribute("aria-expanded", String(open));
  };
  route();
}
function table(columns, rows, opts = {}) {
  const t = el("table");
  const tr = el("tr");
  columns.forEach((c) => {
    const th = el("th", c.num ? { class: "num" } : {});
    if (TERM_HEADERS[c.label]) th.appendChild(termSpan(_t(c.label), TERM_HEADERS[c.label])); else th.textContent = _t(c.label);
    tr.appendChild(th);
  });
  t.appendChild(el("thead")).appendChild(tr);
  const tb = el("tbody");
  rows.forEach((r) => {
    const row = el("tr", opts.rowClass ? { class: opts.rowClass(r) } : {});
    columns.forEach((c) => {
      const td = el("td", c.num ? { class: "num" } : c.cls ? { class: c.cls } : {});
      const v = c.render ? c.render(r, td) : r[c.key];
      if (v instanceof Node) td.appendChild(v); else if (v != null) td.textContent = v;
      row.appendChild(td);
    });
    tb.appendChild(row);
  });
  t.appendChild(tb);
  return t;
}
function scoreList(target, items) {
  target.replaceChildren(...items.map(([k, v]) => {
    const d = el("div"); d.appendChild(el("dt", {}, k)); d.appendChild(el("dd", {}, v)); return d;
  }));
}
function setMsg(id, text, err = false) { const m = $(id); m.textContent = text || ""; m.classList.toggle("err", !!err); }

const state = { results: null, chips: [], demak: null, events: {}, ev: null, chip: null, status: null };

// ------------------------------------------------------------------ status
async function loadStatus() {
  const s = $("status");
  try {
    state.status = await api("/api/status");
    const n = Object.values(state.status.experiments).filter(Boolean).length;
    s.textContent = _t("{device} · {n} models ready", { device: state.status.gpu ? state.status.gpu.replace("NVIDIA GeForce ", "") : "CPU", n });
    s.className = "status ok";
  } catch {
    s.textContent = _t("model server offline: showcase only");
    s.className = "status bad";
  }
}

// ------------------------------------------------------------------ hero tiles
function fillTiles() {
  const byId = Object.fromEntries((state.results?.experiments || []).map((e) => [e.id, e]));
  if (byId.e2_unet_s2) $("t-s2").textContent = fmt(byId.e2_unet_s2.test_iou, 2);
  if (byId.e1_unet_s1) { $("t-s1").textContent = fmt(byId.e1_unet_s1.test_iou, 2); $("r-e1").textContent = fmt(byId.e1_unet_s1.test_iou); }
  const base = state.results?.baselines || [];
  if (base.length) {
    $("r-base").textContent = fmt(Math.max(...base.map((b) => b.test_iou)));
    $("d-otsu").textContent = fmt(Math.max(...base.map((b) => b.test_iou)), 2);
  }
  const w1 = state.demak?.changes.find((c) => c.wave === "wave1");
  if (w1) $("t-demak").textContent = `${Math.round(w1.areas_km2["new flood water"])} km²`;
  if (state.demak) {
    const nOpt = new Set(state.demak.optical.map((o) => o.phase));
    const missing = state.demak.phases.filter((p) => !nOpt.has(p)).length;
    $("t-cloud").textContent = _t("{a} of {b}", { a: missing, b: state.demak.phases.length });
    // home: the largest new water against the January scene (16 Mar, wave 2), from the radar water table
    if (w1) $("h-flood").textContent = `${num(w1.areas_km2["new flood water"], 0)} km²`;
  }
  $("cs-n").textContent = String(Object.values(state.events).filter(Boolean).length);
}

// home: how much more often the most-at-risk places flooded than chance (Demak wave 2, places dry in wave 1)
async function fillHomeRisk() {
  // Demak wave 2, held-out areas: the 20% of land rated most at risk held about 44% of the flooding (docs/findings.md, Phase 7a)
  const hit = 0.44, base = 0.2;
  $("h-x").textContent = `${dec((hit / base).toFixed(1))}×`;
  $("h-x-lab").textContent = _t("more flooding caught in the watch zone than by a random guess ({hit} vs {base}, Demak)", { hit: pct(hit), base: pct(base) });
}

// ------------------------------------------------------------------ chip picker
function renderChipList() {
  const country = $("f-country").value, needS2 = $("f-s2").checked, sort = $("f-sort").value;
  let list = state.chips.filter((c) => (!country || c.country === country) && (!needS2 || c.has_s2));
  const e1 = (c) => c.iou.e1_unet_s1;
  if (sort === "water") list.sort((a, b) => b.water_frac - a.water_frac);
  if (sort === "hard") list.sort((a, b) => (e1(a) ?? 2) - (e1(b) ?? 2));
  if (sort === "id") list.sort((a, b) => a.id.localeCompare(b.id));
  const box = $("chip-list");
  const button = (c) => {
    const b = el("button", { class: "chip", role: "option", "aria-selected": String(state.chip?.id === c.id), title: c.id });
    const img = el("img", { alt: _t("{id} thumbnail", { id: c.id }), loading: "lazy" });
    img.src = `/api/chips/${encodeURIComponent(c.id)}/thumb.png`;
    img.onerror = () => { img.style.visibility = "hidden"; };
    b.appendChild(img);
    b.appendChild(el("span", {}, _t("{country} · {pct} water", { country: c.country, pct: pct(c.water_frac) })));
    b.onclick = () => selectChip(c);
    return b;
  };
  if (isUnseen()) {
    const groups = [["bolivia", "Bolivia ({n})"], ["leftover", "Leftover chips ({n})"]];
    box.replaceChildren(...groups.flatMap(([k, t]) => {
      const part = list.filter((c) => c.group === k);
      return part.length ? [el("p", { class: "chip-group" }, _t(t, { n: part.length })), ...part.map(button)] : [];
    }));
  } else {
    box.replaceChildren(...list.map(button));
  }
}

async function selectChip(c) {
  state.chip = c;
  renderChipList();
  $("chip-title").textContent = c.id;
  const iouE1 = c.iou.e1_unet_s1, iouE2 = c.iou.e2_unet_s2;
  $("chip-meta").textContent = _t("{country} · {pct} water in the label · {kind} · recorded test IoU: E1 {e1}, E2 {e2}", {
    country: c.country, pct: pct(c.water_frac, 1), kind: c.has_s2 ? _t("optical available") : _t("radar only"),
    e1: fmt(iouE1, 2), e2: fmt(iouE2, 2) });
  $("pred").classList.add("hidden");
  $("compare").classList.add("hidden");
  ["im-vh", "im-rgb", "im-label", "im-overlay"].forEach((id) => $(id).removeAttribute("src"));
  $("pred-iou").textContent = "–"; $("pred-small").textContent = ""; $("pred-model").textContent = "";
  $("pred-dry").classList.add("hidden");
  document.querySelectorAll("#try-examples .ex-card").forEach((b) => b.classList.toggle("selected", b.dataset.chip === c.id));
  fillExpSelect();
  setMsg("try-msg", _t("Loading chip…"));
  try {
    const d = await api(`/api/chips/${encodeURIComponent(c.id)}`);
    $("im-vh").src = d.vh; $("im-label").src = d.label;
    $("im-rgb").parentElement.classList.toggle("empty", !d.rgb);
    if (d.rgb) $("im-rgb").src = d.rgb;
    setMsg("try-msg", "");
    $("run-btn").disabled = $("all-btn").disabled = false;
  } catch (e) {
    setMsg("try-msg", _t("Couldn't load the chip ({err}). Is the server running? python -m app.server", { err: _tx(e.message) }), true);
  }
}

function usableExps() {
  const exps = state.results?.experiments || [];
  return exps.filter((e) => (state.chip?.has_s2 || e.inputs === "s1") && (state.status?.experiments?.[e.id] ?? true));
}
function fillExpSelect() {
  const sel = $("exp-select"), prev = sel.value;
  const ok = new Set(usableExps().map((e) => e.id));
  sel.replaceChildren(...(state.results?.experiments || []).map((e) => {
    const o = el("option", { value: e.id }, `${_tx(e.label)}${ok.has(e.id) ? "" : _t(" (needs optical)")}`);
    o.disabled = !ok.has(e.id);
    return o;
  }));
  sel.value = ok.has(prev) ? prev : "e1_unet_s1";
}

async function runChip(exp) {
  return api("/api/predict/chip", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chip_id: state.chip.id, exp }) });
}

async function onRun() {
  const exp = $("exp-select").value;
  const loaded = state.status?.loaded?.includes(exp);
  $("run-btn").disabled = $("all-btn").disabled = true;
  setMsg("try-msg", loaded ? _t("Running…") : _t("Loading the three seed models, then running (first time only)…"));
  try {
    const r = await runChip(exp);
    state.status?.loaded?.push(exp);
    $("im-overlay").src = r.images.overlay; $("im-prob").src = r.images.prob; $("im-err").src = r.images.errors;
    $("pred").classList.remove("hidden");
    const s = r.scores;
    $("pred-iou").textContent = s.iou == null ? "–" : pct(s.iou);
    const dry = isUnseen() && state.chip && state.chip.water_frac < 0.005;
    $("pred-dry").classList.toggle("hidden", !dry);
    if (dry) $("pred-dry").replaceChildren(el("span", {}, _t("pixels wrongly marked as water: {x}", { x: pct(s.false_water_frac, 1) })),
      el("span", { class: "note" }, _t("IoU is not meaningful: the answer key has almost no water.")));
    $("pred-model").textContent = _tx((state.results.experiments.find((e) => e.id === exp) || {}).label || exp);
    $("pred-small").replaceChildren(...[["precision", _t("Precision"), pct(s.precision)], ["recall", _t("Recall"), pct(s.recall)], [null, _t("Water area"), km2(r.water_km2, 2)]]
      .flatMap(([k, t, v], i) => [i ? document.createTextNode(" · ") : null, k ? termSpan(t, k) : document.createTextNode(t), document.createTextNode(` ${v}`)].filter(Boolean)));
    $("pred-say").textContent = s.iou == null ? _t("This chip has no labelled water, so there is no IoU.")
      : _t("The predicted water and the hand-drawn water overlap {p} of their combined area: {q}.", { p: pct(s.iou),
        q: s.iou >= 0.7 ? _t("a close match") : s.iou >= 0.4 ? _t("a partial match") : _t("a weak match; the error map shows where it went wrong") });
    scoreList($("scores"), [
      [_t("IoU (water)"), fmt(s.iou)], [_t("Precision"), fmt(s.precision)], [_t("Recall"), fmt(s.recall)],
      [_t("Predicted water"), km2(r.water_km2, 2)], [_t("Labelled water"), km2(r.label_water_km2, 2)],
      [_t("Inference"), `${Math.round(r.runtime_ms)} ms`],
    ]);
    const label = _tx((state.results.experiments.find((e) => e.id === exp) || {}).label || exp);
    setMsg("try-msg", _t("{label}: ensemble of {n} seeds on {device}. ", { label, n: r.n_models, device: r.device.toUpperCase() }) +
      (s.iou == null ? _t("This chip has no labelled water, so IoU is undefined: look at the false alarms instead.") : ""));
  } catch (e) {
    setMsg("try-msg", _tx(e.message), true);
  } finally {
    $("run-btn").disabled = $("all-btn").disabled = false;
  }
}

async function onCompareAll() {
  const exps = usableExps();
  $("run-btn").disabled = $("all-btn").disabled = true;
  const rows = [];
  const box = $("compare");
  box.classList.remove("hidden");
  for (const [i, e] of exps.entries()) {
    setMsg("try-msg", _t("Running {label} ({i} of {n})…", { label: _tx(e.label), i: i + 1, n: exps.length }));
    try {
      const r = await runChip(e.id);
      rows.push({ label: _tx(e.label), iou: r.scores.iou, p: r.scores.precision, rc: r.scores.recall, km: r.water_km2, ms: r.runtime_ms });
    } catch (err) {
      rows.push({ label: _tx(e.label), error: _tx(err.message) });
    }
  }
  const best = Math.max(...rows.map((r) => r.iou ?? -1));
  box.replaceChildren(el("h3", {}, _t("All models on {id}", { id: state.chip.id })), table([
    { label: "Model", key: "label" },
    { label: "IoU", num: true, render: (r) => r.error || fmt(r.iou) },
    { label: "", cls: "bar-cell", render: (r) => { const d = el("div", { class: "mini-bar" }); d.style.width = `${100 * (r.iou || 0)}%`; return d; } },
    { label: "Precision", num: true, render: (r) => fmt(r.p) },
    { label: "Recall", num: true, render: (r) => fmt(r.rc) },
    { label: "Water", num: true, render: (r) => km2(r.km, 2) },
    { label: "Time", num: true, render: (r) => (r.ms ? `${Math.round(r.ms)} ms` : "") },
  ], rows, { rowClass: (r) => (r.iou === best && best >= 0 ? "best" : "") }));
  setMsg("try-msg", _t("Models that need optical are left out when the chip has no Sentinel-2 image."));
  $("run-btn").disabled = $("all-btn").disabled = false;
}

// ------------------------------------------------------------------ upload
function bindCompare(viewId, sliderId) {
  const v = $(viewId), s = $(sliderId);
  const upd = () => v.style.setProperty("--pos", `${s.value}%`);
  s.addEventListener("input", upd); upd();
}

async function predictFile(file) {
  setMsg("up-msg", _t("Predicting on {name} ({mb} MB)…", { name: file.name, mb: fmt(file.size / 1e6, 1) }));
  $("up-msg").classList.add("busy"); $("drop").classList.add("busy");
  $("up-loc").classList.add("hidden");   // shown again only for an example crop
  document.querySelectorAll("#up-examples button").forEach((b) => { b.disabled = true; });
  $("up-dl").classList.add("hidden");
  const fd = new FormData();
  fd.append("file", file); fd.append("exp", "auto");
  try {
    const r = await api("/api/predict/upload", { method: "POST", body: fd });
    $("up-a").src = r.images.backdrop; $("up-b").src = r.images.overlay;
    $("up-view").classList.remove("hidden");
    $("up-empty").classList.add("hidden"); $("up-result").classList.remove("hidden");
    $("up-km").textContent = r.crs ? km2(r.water_km2) : pct(r.water_frac, 1);
    $("up-say").textContent = _t("The radar model found {km} of water in this {w} × {h} px scene: {share} of the area it could see.",
      { km: r.crs ? km2(r.water_km2) : "–", w: r.shape[1], h: r.shape[0], share: pct(r.water_frac, 1) });
    scoreList($("up-scores"), [
      [_t("Water area"), km2(r.water_km2)], [_t("Share of valid area"), pct(r.water_frac, 1)],
      [_t("Scene"), `${r.shape[1]} × ${r.shape[0]} px`], [_t("NoData"), pct(r.nodata_frac, 1)],
      [_t("Model"), r.exp.startsWith("e1") ? _t("E1 radar") : _t("E2 optical")], [_t("Inference"), `${fmt(r.runtime_ms / 1000, 2)} s`],
    ]);
    $("up-dl").href = r.download; $("up-dl").classList.remove("hidden");
    setMsg("up-msg", _t("{kind} scene, {n}-seed ensemble on {device}", { kind: r.kind.toUpperCase(), n: r.n_models, device: r.device.toUpperCase() }) +
      (r.crs ? `, ${r.crs}.` : _t(". No CRS, so no km².")));
  } catch (e) {
    setMsg("up-msg", _tx(e.message), true);
  } finally {
    $("up-msg").classList.remove("busy"); $("drop").classList.remove("busy");
    document.querySelectorAll("#up-examples button").forEach((b) => { b.disabled = false; });
  }
}

function setupUpload() {
  const drop = $("drop"), input = $("file");
  input.addEventListener("change", () => input.files[0] && predictFile(input.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && predictFile(e.dataTransfer.files[0]));
  setupUploadExamples();
  bindCompare("up-view", "up-slider");
}

// ------------------------------------------------------------------ tooltip helper
function tip(tipEl, card, x, y, rows) {
  tipEl.replaceChildren(...rows);
  tipEl.classList.remove("hidden");
  const cw = card.clientWidth, tw = tipEl.offsetWidth;
  tipEl.style.left = `${Math.min(cw - tw - 8, x + 14)}px`;
  tipEl.style.top = `${y + 12}px`;
}
function tipRow(value, key, color) {
  const r = el("div", { class: "row" });
  if (color) { const k = el("span", { class: "key" }); k.style.background = color; r.appendChild(k); }
  r.appendChild(el("span", { class: "tv" }, value));
  if (key) r.appendChild(el("span", { class: "tk" }, key));
  return r;
}

// ------------------------------------------------------------------ results chart
function renderResults() {
  const exps = state.results.experiments, base = state.results.baselines;
  const rows = [...exps.map((e) => ({ ...e, kind: e.inputs === "s1" ? "dl" : "dl-opt" })), ...base.map((b) => ({ ...b, kind: "base" }))];
  const COLOR = { dl: "var(--blue)", "dl-opt": "var(--blue-light)", base: "var(--baseline)" };
  const W = 900, L = 250, R = 70, rowH = 34, top = 8, H = top + rows.length * rowH + 28;
  const x = (v) => L + v * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
  for (let t = 0; t <= 1.0001; t += 0.2) {
    s.appendChild(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: top, y2: H - 22 }));
    s.appendChild(svg("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, fmt(t, 1)));
  }
  const card = $("bar-chart").parentElement;
  let tipEl = card.querySelector(".tooltip");
  if (!tipEl) { tipEl = el("div", { class: "tooltip hidden" }); card.appendChild(tipEl); }
  rows.forEach((r, i) => {
    const y = top + i * rowH, h = 18, cy = y + rowH / 2;
    const color = COLOR[r.kind];
    s.appendChild(svg("text", { x: L - 10, y: cy + 4, "text-anchor": "end" }, _tx(r.label)));
    const g = svg("g");
    const w = Math.max(0, x(r.test_iou) - x(0));
    // bar anchored to the baseline, 4px rounded data end
    g.appendChild(svg("path", { class: "mark", fill: color,
      d: `M${x(0)},${cy - h / 2} h${Math.max(0, w - 4)} a4,4 0 0 1 4,4 v${h - 8} a4,4 0 0 1 -4,4 h${-Math.max(0, w - 4)} z` }));
    if (r.test_iou_std) {
      g.appendChild(svg("line", { x1: x(r.test_iou - r.test_iou_std), x2: x(r.test_iou + r.test_iou_std), y1: cy, y2: cy, stroke: "#191919", "stroke-width": 1.5 }));
    }
    (r.test_seeds || []).forEach((sd) => g.appendChild(svg("circle", { cx: x(sd.iou), cy, r: 4, fill: "#fff", stroke: "#191919", "stroke-width": 1.5 })));
    s.appendChild(g);
    s.appendChild(svg("text", { class: "val", x: x(Math.min(1, r.test_iou + (r.test_iou_std || 0))) + 8, y: cy + 4 }, fmt(r.test_iou)));
    const hit = svg("rect", { class: "hit", x: 0, y, width: W, height: rowH });
    hit.addEventListener("pointermove", (ev) => {
      const b = card.getBoundingClientRect();
      const out = [tipRow(fmt(r.test_iou), _t("test IoU") + (r.test_iou_std ? ` ± ${fmt(r.test_iou_std)}` : ""), color), el("div", { class: "tk" }, _tx(r.label))];
      if (r.test_seeds) out.push(el("div", { class: "tk" }, _t("seeds: ") + r.test_seeds.map((sd) => fmt(sd.iou)).join(isID() ? "; " : ", ")));
      if (r.valid_iou) out.push(el("div", { class: "tk" }, _t("valid IoU {v}", { v: fmt(r.valid_iou) })));
      tip(tipEl, card, ev.clientX - b.left, ev.clientY - b.top, out);
    });
    hit.addEventListener("pointerleave", () => tipEl.classList.add("hidden"));
    s.appendChild(hit);
  });
  $("bar-chart").replaceChildren(s);
  $("results-table").replaceChildren(table([
    { label: "Experiment", render: (r) => _tx(r.label) },
    { label: "Inputs", render: (r) => (r.inputs || "s1").toUpperCase().replace("S1S2", "S1+S2") },
    { label: "Valid IoU", num: true, render: (r) => fmt(r.valid_iou) },
    { label: "Test IoU", num: true, render: (r) => fmt(r.test_iou) + (r.test_iou_std ? ` ± ${fmt(r.test_iou_std)}` : "") },
    { label: "Precision", num: true, render: (r) => fmt(r.precision, 2) },
    { label: "Recall", num: true, render: (r) => fmt(r.recall, 2) },
  ], rows));
}

// ------------------------------------------------------------------ Demak timeline (two charts, one x axis)
// ------------------------------------------------------------------ case studies (one event at a time)
const yearOf = (iso) => iso.slice(0, 4);

function renderTimeline(d) {
  const rain = d.rainfall, pts = d.water_table.filter((r) => r.date);
  const markers = d.markers || [];
  const t = (iso) => Date.parse(iso + "T00:00:00Z");
  const dates = [...rain.map((r) => r.date.slice(0, 10)), ...pts.map((p) => p.date)].sort();
  const t0 = t(dates[0]), t1 = t(dates[dates.length - 1]);
  const W = 900, L = 56, R = 24;
  const x = (iso) => L + ((t(iso) - t0) / (t1 - t0)) * (W - L - R);
  const day = 86400000, dx = ((W - L - R) * day) / (t1 - t0);
  const card = $("water-chart").parentElement, tipEl = $("tl-tip");

  function frame(H, top, bottom, ymax, ticks) {
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    const y = (v) => H - bottom - (v / ymax) * (H - top - bottom);
    ticks.forEach((v) => {
      s.appendChild(svg("line", { class: "gridline", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
      s.appendChild(svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, `${v}`));
    });
    markers.forEach((b) => s.appendChild(svg("line", { x1: x(b.date), x2: x(b.date), y1: top - 6, y2: H - bottom,
      stroke: "var(--accent)", "stroke-width": 1.5, "stroke-dasharray": "4 3" })));
    return { s, y };
  }
  const niceStep = (m) => [50, 100, 200, 250, 500, 1000].find((s) => m / s <= 4) || 2000;
  const wmax = Math.max(...pts.map((p) => p.water_outside_permanent_km2));
  const step = niceStep(wmax), ymax = Math.ceil((wmax * 1.15) / step) * step;
  const ticks = []; for (let v = 0; v <= ymax; v += step) ticks.push(v);
  const wf = frame(300, 34, 26, ymax, ticks);
  markers.forEach((b) => wf.s.appendChild(svg("text", { x: x(b.date) + 5, y: 26, style: "fill:var(--accent);font-weight:600" }, `${_tx(b.label)} · ${dayLabel(b.date)}`)));
  const path = pts.map((p, i) => `${i ? "L" : "M"}${x(p.date)},${wf.y(p.water_outside_permanent_km2)}`).join(" ");
  wf.s.appendChild(svg("path", { d: path, fill: "none", stroke: "var(--series-1)", "stroke-width": 2 }));
  pts.forEach((p, i) => {
    const cx = x(p.date), cy = wf.y(p.water_outside_permanent_km2);
    wf.s.appendChild(svg("circle", { cx, cy, r: 5, fill: "var(--series-1)", stroke: "#fff", "stroke-width": 2 }));
    const dip = i > 0 && i < pts.length - 1 && p.water_outside_permanent_km2 < pts[i - 1].water_outside_permanent_km2 &&
      p.water_outside_permanent_km2 < pts[i + 1].water_outside_permanent_km2;
    wf.s.appendChild(svg("text", { class: "val", x: cx, y: dip ? cy + 20 : cy - 11, "text-anchor": "middle" }, `${Math.round(p.water_outside_permanent_km2)}`));
  });
  const rmax = Math.max(20, Math.ceil(Math.max(0, ...rain.map((r) => r.rain_mm)) / 20) * 20);
  const rf = frame(150, 10, 26, rmax, [0, rmax / 2, rmax]);
  rain.forEach((r) => {
    const h = rf.y(0) - rf.y(r.rain_mm);
    if (h > 0) rf.s.appendChild(svg("rect", { x: x(r.date.slice(0, 10)) - dx * 0.4, y: rf.y(r.rain_mm), width: Math.max(1, dx * 0.8), height: h, fill: "var(--baseline)", rx: 1 }));
  });
  for (let m = new Date(t0); m.getTime() <= t1; m.setUTCMonth(m.getUTCMonth() + 1)) {
    m.setUTCDate(1);
    if (m.getTime() < t0) continue;
    const iso = m.toISOString().slice(0, 10);
    rf.s.appendChild(svg("text", { x: x(iso), y: 150 - 6, "text-anchor": "middle" }, `1 ${months()[m.getUTCMonth()]}`));
  }
  const hairs = [wf, rf].map((f, i) => { const l = svg("line", { x1: 0, x2: 0, y1: 0, y2: i ? 124 : 274, stroke: "#191919", "stroke-width": 1, visibility: "hidden" }); f.s.appendChild(l); return l; });
  const rainBy = Object.fromEntries(rain.map((r) => [r.date.slice(0, 10), r.rain_mm]));
  [wf.s, rf.s].forEach((s) => {
    const hit = svg("rect", { class: "hit", x: L, y: 0, width: W - L - R, height: s.viewBox.baseVal.height });
    s.appendChild(hit);
    hit.addEventListener("pointermove", (ev) => {
      const box = s.getBoundingClientRect(), vx = ((ev.clientX - box.left) / box.width) * W;
      const ms = t0 + Math.round(((vx - L) / (W - L - R)) * (t1 - t0) / day) * day;
      const iso = new Date(Math.min(t1, Math.max(t0, ms))).toISOString().slice(0, 10);
      hairs.forEach((h) => { h.setAttribute("x1", x(iso)); h.setAttribute("x2", x(iso)); h.setAttribute("visibility", "visible"); });
      const near = pts.reduce((a, p) => (Math.abs(t(p.date) - t(iso)) < Math.abs(t(a.date) - t(iso)) ? p : a));
      const rows = [el("div", { class: "tk" }, `${dayLabel(iso)} ${yearOf(iso)}`),
        tipRow(rainBy[iso] == null ? "–" : `${fmt(rainBy[iso], 1)} mm`, _t("rain"), "var(--baseline)")];
      const gap = Math.round((t(iso) - t(near.date)) / day);
      rows.push(tipRow(`${Math.round(near.water_outside_permanent_km2)} km²`,
        gap === 0 ? _t("water · {label}", { label: _tx(near.label) }) : _t("water at nearest pass ({date})", { date: dayLabel(near.date) }), "var(--series-1)"));
      const cb = card.getBoundingClientRect();
      tip(tipEl, card, ev.clientX - cb.left, ev.clientY - cb.top, rows);
    });
    hit.addEventListener("pointerleave", () => { tipEl.classList.add("hidden"); hairs.forEach((h) => h.setAttribute("visibility", "hidden")); });
  });
  $("water-chart").replaceChildren(wf.s);
  $("rain-chart").replaceChildren(rf.s);

  const baseRow = d.water_table.find((r) => r.phase === d.baseline);
  $("demak-table").replaceChildren(table([
    { label: "Radar pass", render: (r) => r.local_time || r.date },
    { label: "Phase", render: (r) => _tx(r.label) },
    { label: "Water outside permanent (km²)", num: true, render: (r) => fmt(r.water_outside_permanent_km2, 1) },
    { label: _t("New vs {date} (km²)", { date: baseRow ? dayLabel(baseRow.date) : _t("baseline") }), num: true, render: (r) => fmt(r.new_vs_before_km2, 1) },
    { label: "Rain, previous 7 days (mm)", num: true, render: (r) => fmt(r.rain_7d_mm, 0) },
  ], d.water_table));
}

const LEGENDS_EN = {
  water: [["var(--water)", "water (radar model)"], ["var(--perm)", "permanent water or sea (JRC)"], ["var(--dry)", "dry"], ["var(--nodata)", "no data"]],
  change: [["var(--new)", "new flood water"], ["var(--perm)", "water already there before, or sea"], ["var(--receded)", "water receded"], ["var(--dry)", "dry"], ["var(--nodata)", "no data"]],
  sar: [["#111", "dark: smooth surface (water)"], ["#ddd", "bright: rough land, buildings"]],
  optical: [["#6b8f5a", "true colour (Sentinel-2)"], ["#fff", "white: cloud"]],
  susceptibility: [["#74290c", "most at risk (top 10% of land)"], ["#ec6c35", "middle"], ["#fbd9c4", "least at risk"],
    ["var(--nodata)", "no data"]],
};
const LEGENDS = new Proxy(LEGENDS_EN, { get: (o, k) => (o[k] || []).map(([c, txt]) => [c, _t(txt)]) });
const view = { s: 1, tx: 0, ty: 0 };
const mapState = { byId: {} };
const changeName = (c) => (c.wave.startsWith("wave") ? _t("Wave {n}", { n: c.wave.slice(4) }) : _tx(c.wave[0].toUpperCase() + c.wave.slice(1)));

// events that span two seasons show the year with their dates
const evDay = (d, iso) => (d.show_year && iso ? `${dayLabel(iso)} ${yearOf(iso)}` : dayLabel(iso));

function layerOptions(d) {
  const dates = Object.fromEntries(d.water_table.map((r) => [r.phase, r.date]));

  const optDate = Object.fromEntries(d.optical.map((o) => [o.phase, o.acq_time.slice(0, 10)]));
  const opts = d.layers.map((l) => {
    const when = l.kind === "optical" ? optDate[l.phase] : dates[l.phase];
    const kind = _t({ water: "Water", sar: "Radar", optical: "Optical" }[l.kind]);
    return { id: l.id, kind: l.kind, file: l.file, text: `${kind} · ${when ? evDay(d, when) : "?"} (${_tx(d.phase_labels[l.phase])})` };
  });
  (d.susceptibility?.layers || []).forEach((l) => opts.push({ id: l.id, kind: "susceptibility", file: l.file,
    text: `${_tx(l.text)} ${_t("(trained on wave 1)")}` }));
  (d.transfer?.layers || []).forEach((l) => opts.push({ id: l.id, kind: "susceptibility", file: l.file, text: _tx(l.text) }));
  d.changes.forEach((c) => opts.push({ id: c.id, kind: "change", file: c.file,
    text: `${_t("Change")} · ${c.wave.startsWith("wave") ? changeName(c).toLowerCase() : changeName(c)} (${evDay(d, dates[c.from])} → ${evDay(d, dates[c.to])})` }));
  return opts;
}

function applyLayers() {
  const a = mapState.byId[$("lay-a").value], b = mapState.byId[$("lay-b").value];
  if (!a || !b) return;
  $("map-a").src = a.file; $("map-b").src = b.file;
  $("tag-a").textContent = a.text; $("tag-b").textContent = b.text;
  const seen = new Set();
  const items = [...new Set([a.kind, b.kind])].flatMap((k) => LEGENDS[k]).filter(([c]) => !seen.has(c) && seen.add(c));
  $("map-legend").replaceChildren(...items.map(([c, t]) => {
    const li = el("li"); const i = el("i"); i.style.background = c; i.style.border = "1px solid var(--grid)"; li.appendChild(i); li.appendChild(document.createTextNode(t)); return li;
  }));
}

function showPreset(a, b) { $("lay-a").value = a; $("lay-b").value = b; applyLayers(); }

function loadMaps(d) {
  const opts = layerOptions(d);
  mapState.byId = Object.fromEntries(opts.map((o) => [o.id, o]));
  const has = (id) => id in mapState.byId;
  ["lay-a", "lay-b"].forEach((id) => $(id).replaceChildren(...opts.map((o) => el("option", { value: o.id }, o.text))));
  const presets = [];
  // an event can name its own comparisons (Demak: wave 2 began with rain before the breach)
  if (d.map_presets) d.map_presets.forEach(([label, a, b]) => presets.push([_tx(label), a, b]));
  else d.changes.forEach((c) => presets.push([_t("{name}: before vs during", { name: changeName(c) }), `water_${c.from}`, `water_${c.to}`]));
  $("presets-note").textContent = _tx(d.map_presets_note) || "";
  $("presets-note").classList.toggle("hidden", !d.map_presets_note);
  const opt = d.layers.find((l) => l.kind === "optical" && has(`sar_${l.phase}`));
  if (opt) presets.push([_t("Radar vs optical"), `sar_${opt.phase}`, opt.id]);
  const lastTo = d.changes.length ? d.changes[d.changes.length - 1].to : null;
  // show the risk map of whichever model scored best (all features)
  const res = d.transfer ? d.transfer.results.all : d.susceptibility?.results.all;
  const score = (k) => (d.transfer ? Object.values(res?.[k] || {})[0]?.auc?.mean : res?.[k]?.wave2_heldout_auc?.mean) ?? -1;
  const riskKind = score("logreg") > score("cnn") ? "logreg" : "cnn";
  const riskId = has(`susceptibility_${riskKind}`) ? `susceptibility_${riskKind}` : "susceptibility_cnn";
  if (has(riskId) && lastTo) presets.push([d.transfer ? _t("Predicted risk vs actual flood") : _t("Risk map vs {name}", { name: changeName(d.changes[d.changes.length - 1]).toLowerCase() }), riskId, `water_${lastTo}`]);
  mapState.presets = Object.fromEntries(presets.map(([label, a, b]) => [label, [a, b]]));
  $("presets").replaceChildren(...presets.filter(([, a, b]) => has(a) && has(b)).map(([label, a, b]) => {
    const btn = el("button", {}, label); btn.onclick = () => showPreset(a, b); return btn;
  }));
  const first = d.changes[0];
  const [a0, b0] = first && has(first.id) ? [`water_${first.to}`, first.id] : [opts[0].id, opts[opts.length - 1].id];
  showPreset(has(a0) ? a0 : opts[0].id, has(b0) ? b0 : opts[opts.length - 1].id);
  view.s = 1; view.tx = view.ty = 0;
  $("map-a").style.transform = $("map-b").style.transform = "";
}

function setupMapControls() {
  ["lay-a", "lay-b"].forEach((id) => $(id).addEventListener("change", applyLayers));
  bindCompare("map-view", "map-slider");
  const mv = $("map-view"), imgs = [$("map-a"), $("map-b")];
  const render = () => {
    imgs.forEach((im) => { im.style.transform = `translate(${view.tx}px, ${view.ty}px) scale(${view.s})`; });
    mv.classList.toggle("zoomed", view.s > 1.01);
  };
  const clamp = () => {
    const w = mv.clientWidth, h = mv.clientHeight;
    view.s = Math.min(12, Math.max(1, view.s));
    view.tx = Math.min(0, Math.max(w - w * view.s, view.tx));
    view.ty = Math.min(0, Math.max(h - h * view.s, view.ty));
  };
  const zoomAt = (f, px, py) => {
    const s0 = view.s; view.s = Math.min(12, Math.max(1, s0 * f));
    const k = view.s / s0; view.tx = px - k * (px - view.tx); view.ty = py - k * (py - view.ty);
    clamp(); render();
  };
  mv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const b = mv.getBoundingClientRect();
    zoomAt(e.deltaY < 0 ? 1.25 : 0.8, e.clientX - b.left, e.clientY - b.top);
  }, { passive: false });
  $("zin").onclick = () => zoomAt(1.5, mv.clientWidth / 2, mv.clientHeight / 2);
  $("zout").onclick = () => zoomAt(1 / 1.5, mv.clientWidth / 2, mv.clientHeight / 2);
  $("zreset").onclick = () => { view.s = 1; view.tx = view.ty = 0; render(); };
  let drag = null;
  mv.addEventListener("pointerdown", (e) => {
    if (e.target.closest("input, button")) return;
    drag = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty };
    mv.setPointerCapture(e.pointerId); mv.classList.add("drag");
  });
  mv.addEventListener("pointermove", (e) => {
    const b = mv.getBoundingClientRect();
    if (drag) { view.tx = drag.tx + e.clientX - drag.x; view.ty = drag.ty + e.clientY - drag.y; clamp(); render(); }
    if (!state.ev) return;
    const [lon0, lat0, lon1, lat1] = state.ev.bbox;
    const u = (e.clientX - b.left - view.tx) / view.s / b.width, v = (e.clientY - b.top - view.ty) / view.s / b.height;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {
      const lon = lon0 + u * (lon1 - lon0), lat = lat1 - v * (lat1 - lat0);
      $("map-coords").textContent = `${dec(Math.abs(lat).toFixed(4))}° ${lat < 0 ? _t("S") : _t("N")}, ${dec(lon.toFixed(4))}° ${_t("E")}`;
    }
  });
  const end = () => { drag = null; mv.classList.remove("drag"); };
  mv.addEventListener("pointerup", end); mv.addEventListener("pointercancel", end);
  window.addEventListener("resize", () => { clamp(); render(); });
}

function renderCaseCards(d) {
  const dates = Object.fromEntries(d.water_table.map((r) => [r.phase, r.date]));
  const cards = d.changes.map((c) => {
    const box = el("article", { class: "card" });
    const a = c.areas_km2;
    box.appendChild(el("h3", {}, `${changeName(c)} · ${evDay(d, dates[c.from])} → ${evDay(d, dates[c.to])}`));
    const p = el("p"); p.appendChild(el("b", {}, _t("{km} of new flood water", { km: km2(a["new flood water"]) })));
    p.appendChild(document.createTextNode(_t("; {perm} permanent or already water; {rec} receded.", { perm: km2(a["permanent / already water"], 0), rec: km2(a["water receded"]) })));
    box.appendChild(p);
    if (c.note) box.appendChild(el("p", { class: "note" }, _tx(c.note)));
    return box;
  });
  // agreement card: the event's note, or a summary of the land-only rows
  const land = d.agreement.filter((r) => r.scope === "land only" && r.reference.startsWith("S2"));
  const agreeText = _tx(d.notes?.agreement) || (land.length
    ? _t("On land only (permanent water removed), the radar and optical models agree with IoU {ious}. ", { ious: land.map((r) => fmt(r.iou, 2)).join(isID() ? "; " : ", ") }) +
      _t("Water covers {shares} of the clear land.", { shares: land.map((r) => _t("{a} (radar) vs {b} (optical)", { a: pct(r.radar_water_frac, 1), b: pct(r.ref_water_frac, 1) })).join("; ") })
    : _t("No optical scene under the cloud limit overlaps a radar pass, so there is no optical check for this event."));
  const ac = el("article", { class: "card" });
  ac.appendChild(el("h3", {}, _t("Do radar and optical agree?")));
  ac.appendChild(el("p", {}, agreeText));
  $("change-cards").replaceChildren(...cards, ...(d.hide_optical ? [] : [ac]));

  const scoped = d.agreement.some((r) => r.scope === "land only") ? d.agreement.filter((r) => r.scope === "land only") : d.agreement;
  const ag = scoped.filter((r) => r.reference.startsWith("S2"));
  $("agree-table").replaceChildren(ag.length ? table([
    { label: "Optical", render: (r) => dayLabel(String(r["optical date"]).slice(0, 10)) },
    { label: "Radar", render: (r) => dayLabel(String(r["radar date"]).slice(0, 10)) },
    { label: "Scope", render: (r) => _t(r.scope || "whole box") },
    { label: "IoU", num: true, render: (r) => fmt(r.iou, 2) },
    { label: "Precision", num: true, render: (r) => fmt(r.precision, 2) },
    { label: "Recall", num: true, render: (r) => fmt(r.recall, 2) },
    { label: "Clear", num: true, render: (r) => pct(r.valid_frac) },
  ], ag) : el("p", { class: "note" }, _t("No usable optical scene for this event.")));
  $("cloud-table").replaceChildren(d.optical.length ? table([
    { label: "Optical scene", render: (r) => dayLabel(r.acq_time.slice(0, 10)) },
    { label: "Cloud over the box", num: true, render: (r) => pct(r.cloud_frac) },
    { label: "", cls: "bar-cell", render: (r) => { const b = el("div", { class: "mini-bar" }); b.style.width = `${100 * (r.cloud_frac || 0)}%`; b.style.background = "var(--baseline)"; return b; } },
  ], d.optical) : el("p", { class: "note" }, _t("None: every Sentinel-2 scene in the date windows was over 60% cloud.")));
  const optPhases = new Set(d.optical.map((o) => o.phase));
  const noOpt = d.water_table.filter((r) => !optPhases.has(r.phase));
  const allClear = d.water_table.every((r) => (r.nodata_frac ?? 0) < 0.01);
  $("cloud-note").textContent = _t("Optical had no usable scene (under 60% cloud) for {a} of {b} radar dates", { a: noOpt.length, b: d.water_table.length }) +
    (noOpt.length ? ` (${noOpt.map((r) => dayLabel(r.date)).join(", ")})` : "") +
    (allClear ? _t(". Radar saw the whole area on all {n} dates.", { n: d.water_table.length }) : ".");
}

async function selectEvent(name) {
  if (!state.events[name]) state.events[name] = await fetch(`assets/${name}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const d = state.events[name];
  if (!d) return;
  state.ev = d;
  document.querySelectorAll("#event-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.event === name)));
  document.querySelectorAll("#ev-cards .ev-card").forEach((b) => b.setAttribute("aria-current", String(b.dataset.event === name)));
  $("ev-title").textContent = _tx(d.title);
  $("ev-summary").textContent = _tx(d.summary || d.description);
  $("ev-unverified").classList.toggle("hidden", d.verified);
  $("ev-hard").classList.toggle("hidden", !d.hard_case);
  $("ev-notes").replaceChildren(...(d.notes_box || []).map((n) => el("li", {}, _tx(n))));
  $("ev-notes").classList.toggle("hidden", !(d.notes_box || []).length);
  ["ev-timeline", "ev-table"].forEach((id) => $(id).classList.toggle("hidden", !!d.hide_timeline));
  $("ev-optical").classList.toggle("hidden", !!d.hide_optical);
  if (!d.hide_timeline) renderTimeline(d);
  loadMaps(d);
  renderCaseCards(d);
}

function setupEvents(list) {
  $("event-tabs").replaceChildren(...list.map((e) => {
    const b = el("button", { role: "tab", "data-event": e.event }, _tx(e.short));
    b.onclick = () => selectEvent(e.event);
    return b;
  }));
  $("event-tabs").classList.toggle("hidden", list.length < 2);
  // picture cards: one per flood; a click opens it in the viewer below
  $("ev-cards").replaceChildren(...list.map((e) => {
    const d = state.events[e.event] || {};
    const pick = (k) => (d.layers || []).find((l) => l.kind === k);
    const lay = pick("change") || pick("water") || pick("sar");
    const b = el("button", { class: "ev-card", "data-event": e.event, type: "button" });
    if (lay) b.appendChild(el("img", { src: lay.file, alt: "", loading: "lazy" }));
    const t = el("span", { class: "ev-txt" });
    t.appendChild(el("b", {}, _tx(e.short)));
    t.appendChild(el("span", {}, _tx(e.title)));
    const top = (d.changes || []).reduce((a, c) => Math.max(a, c.areas_km2?.["new flood water"] ?? 0), 0);
    if (top) t.appendChild(el("span", { class: "ev-num" }, _t("up to {km} of new flood water", { km: km2(top, 0) })));
    b.appendChild(t);
    b.onclick = async () => { await selectEvent(e.event); $("demak").scrollIntoView({ behavior: "smooth" }); };
    return b;
  }));
  setupMapControls();
  return selectEvent(list[0].event);
}

// ------------------------------------------------------------------ susceptibility
const _tr = (o) => new Proxy(o, { get: (x, k) => (k in x ? _t(x[k]) : undefined) });
const MODEL_LABEL = _tr({ cnn: "CNN (U-Net)", logreg: "Logistic regression" });
const MODEL_SHORT = _tr({ cnn: "CNN", logreg: "LogReg" });
const VARIANT_LABEL = _tr({ all: "all features", terrain_only: "terrain only" });
const FEATURE_LABEL = _tr({
  elev: "elevation", slope: "slope", hand: "height above river", log_upa: "upstream drainage area",
  dist_river_km: "distance to river", occurrence: "water history (JRC)", wc_10: "trees", wc_20: "shrubland",
  wc_30: "grassland", wc_40: "cropland", wc_50: "built-up", wc_60: "bare ground", wc_80: "open water",
  wc_90: "herbaceous wetland", wc_95: "mangrove",
});

function renderRisk() {
  const sus = state.demak?.susceptibility;
  if (!sus) { $("risk-missing").classList.remove("hidden"); return; }
  $("risk-body").classList.remove("hidden");
  $("risk-quick").classList.toggle("hidden", !sus.quick);
  const rows = [];
  for (const [variant, models] of Object.entries(sus.results)) {
    for (const [kind, m] of Object.entries(models)) rows.push({ variant, kind, m });
  }
  const pm = (r, k) => { const sp = el("span", { class: "nowrap" }, fmt(r.m[k].mean)); sp.appendChild(el("small", {}, ` ± ${fmt(r.m[k].std, 3)}`)); return sp; };
  const best = rows.reduce((a, r) => (r.m.wave2_heldout_auc.mean > a.m.wave2_heldout_auc.mean ? r : a));
  $("rk-capture").textContent = pct(best.m.wave2_heldout_capture20.mean);
  $("rk-auc").textContent = fmt(best.m.wave2_heldout_auc.mean, 2);
  // call it a tie when the gap to the best other model is within the folds' spread
  const others = rows.filter((r) => r.kind !== best.kind);
  const runner = others.reduce((a, r) => (!a || r.m.wave2_heldout_auc.mean > a.m.wave2_heldout_auc.mean ? r : a), null);
  const tie = runner && best.m.wave2_heldout_auc.mean - runner.m.wave2_heldout_auc.mean <
    Math.max(best.m.wave2_heldout_auc.std, runner.m.wave2_heldout_auc.std);
  $("rk-best").textContent = tie ? _t("CNN ≈ LogReg") : MODEL_LABEL[best.kind];
  $("rk-best").nextElementSibling.textContent = tie ? _t("the models tie: the gap is within the spread across folds") : _t("best model (wave-2 AUC)");
  const base = rows[0].m.wave2_heldout_base_rate.mean;
  $("risk-table").replaceChildren(table([
    { label: "Model", render: (r) => (r.random ? _t("Random map") : `${MODEL_SHORT[r.kind]} · ${VARIANT_LABEL[r.variant]}`) },
    { label: "Wave 1 AUC", num: true, render: (r) => (r.random ? fmt(0.5) : pm(r, "wave1_heldout_auc")) },
    { label: "Wave 2 AUC", num: true, render: (r) => (r.random ? fmt(0.5) : pm(r, "wave2_heldout_auc")) },
    { label: "Flooding in the watch zone", num: true, render: (r) => (r.random ? "20%" : pct(r.m.wave2_heldout_capture20.mean)) },
    { label: "Wave 2 AP", num: true, render: (r) => (r.random ? fmt(base, 2) : fmt(r.m.wave2_heldout_ap.mean, 2)) },
  ], [...rows, { random: true }], { rowClass: (r) => (r === best ? "best" : "") }));

  // coefficient chart: diverging bars around zero
  const co = sus.coefficients || [];
  if (co.length) {
    const W = 520, L = 160, R = 10, rowH = 24, H = co.length * rowH + 10;
    const mx = Math.max(...co.map((c) => Math.abs(c.coef_per_std))) || 1;
    const x0 = L + (W - L - R) / 2, sc = ((W - L - R) / 2 - 44) / mx;   // leave room for the value labels
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    g.appendChild(svg("line", { x1: x0, x2: x0, y1: 0, y2: H, stroke: "var(--grid)" }));
    co.forEach((c, i) => {
      const y = 5 + i * rowH, v = c.coef_per_std, w = Math.abs(v) * sc;
      g.appendChild(svg("text", { x: L - 8, y: y + 15, "text-anchor": "end" }, FEATURE_LABEL[c.feature] || c.feature));
      g.appendChild(svg("rect", { x: v >= 0 ? x0 : x0 - w, y: y + 4, width: Math.max(1, w), height: 14, rx: 3,
        fill: v >= 0 ? "var(--brick)" : "var(--series-1)" }));
      g.appendChild(svg("text", { x: v >= 0 ? x0 + w + 4 : x0 - w - 4, y: y + 15, "text-anchor": v >= 0 ? "start" : "end" }, (v >= 0 ? "+" : "") + fmt(v, 2)));
    });
    $("risk-coef").replaceChildren(g);
  }
  const toMap = async (event) => {
    await selectEvent(event);
    const key = Object.keys(mapState.presets || {}).find((k) => mapState.presets[k][0].startsWith("susceptibility_"));
    if (key) showPreset(...mapState.presets[key]);
    // the map viewer is on the case-study page: open it there (history entry, so Back returns here)
    history.pushState(null, "", "#demak");
    showPage("deteksi", document.querySelector("#demak .map-tools"));
  };
  $("risk-map-btn").onclick = () => toMap("demak_2024");
  renderTransfer(best, toMap);
  renderKalCombined();
}

function renderTransfer(demakBest, toMap) {
  const evs = Object.values(state.events).filter((e) => e && e.transfer);
  if (!evs.length) return;
  $("transfer").classList.remove("hidden");
  const rows = [];
  for (const ev of evs) {
    const tr = ev.transfer, wave = Object.keys(tr.label_counts)[0];
    const lc = tr.label_counts[wave];
    for (const kind of ["logreg", "cnn"]) {
      const m = tr.results.all?.[kind]?.[wave];
      if (m) rows.push({ ev, kind, m, share: lc.flooded / (lc.flooded + lc.dry), km: lc.flooded * 0.0009 });
    }
  }
  const range = (kind, ok) => {
    const v = rows.filter((r) => r.kind === kind && ok(r)).map((r) => r.m.auc.mean);
    return v.length ? (v.length > 1 ? `${fmt(Math.min(...v), 2)}–${fmt(Math.max(...v), 2)}` : fmt(v[0], 2)) : "–";
  };
  const easy = (r) => !r.ev.hard_case;
  $("tr-lr").textContent = range("logreg", easy);
  $("tr-cnn").textContent = range("cnn", easy);
  if (evs.some((e) => e.hard_case)) {
    $("tr-lr").nextElementSibling.textContent = _t("logistic regression: AUC on the new events (range, hard case excluded)");
    $("tr-cnn").nextElementSibling.textContent = _t("CNN: AUC on the new events (range, hard case excluded)");
  }
  $("tr-vs").textContent = fmt(demakBest.m.wave2_heldout_auc.mean, 2);
  $("transfer-table").replaceChildren(table([
    { label: "New event", render: (r) => { const sp = el("span", {}, _tx(r.ev.short)); if (r.ev.hard_case) sp.appendChild(el("small", {}, _t(" · hard case"))); return sp; } },
    { label: "Model", render: (r) => MODEL_SHORT[r.kind] },
    { label: "Flooded (radar)", num: true, render: (r) => `${Math.round(r.km)} km² · ${pct(r.share)}` },
    { label: "AUC", num: true, render: (r) => { const sp = el("span", { class: "nowrap" }, fmt(r.m.auc.mean)); if (r.m.auc.std) sp.appendChild(el("small", {}, ` ± ${fmt(r.m.auc.std, 3)}`)); return sp; } },
    { label: "Flooding in the watch zone", num: true, render: (r) => pct(r.m.capture20.mean) },
    { label: "AP", num: true, render: (r) => `${fmt(r.m.ap.mean, 2)}` },
    { label: "", render: (r) => { if (r.kind !== "logreg") return null; const b = el("button", { class: "small" }, _t("Map ↑")); b.onclick = () => toMap(r.ev.event); return b; } },
  ], rows, { rowClass: (r) => (r.ev.hard_case ? "muted" : "") }));
}

// Kalimantan (Phase 8b): the combined 8-area model is the main model there (new island, no flood history);
// the Demak w1 model is scored beside it. Numbers: assets/kalimantan_combined.json (scripts/phase8b_kalimantan.py).
async function renderKalCombined() {
  const d = await fetch("assets/kalimantan_combined.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!d || !Object.keys(d.events || {}).length) return;
  $("kal-combined").classList.remove("hidden");
  const name = (ev) => _tx(state.events[ev]?.short || ev);
  const MODELS = [["combined", "ensemble", true], ["combined", "cnn"], ["combined", "logreg"], ["combined", "mlp"],
    ["demak_w1", "ensemble"], ["demak_w1", "cnn"], ["demak_w1", "logreg"]];
  const label = (src, kind, main) => {
    const k = kind === "mlp" ? _t("MLP (no spatial context)") : kind === "cnn" ? _t("CNN (3 seeds)") : potentialLabel(kind);
    const who = src === "combined" ? _tx("Combined model, 8 areas") : _tx("Demak w1 model (comparison)");
    return main ? `${k} · ${mainTag()}: ${who}` : `${k} · ${who}`;
  };
  const rows = [];
  for (const [ev, e] of Object.entries(d.events)) {
    for (const [src, kind, main] of MODELS) {
      const s = e[src]?.[kind];
      if (s) rows.push({ ev, src, kind, main, s, hard: !!state.events[ev]?.hard_case });
    }
  }
  const evs = Object.keys(d.events);
  for (const [src, kind, main] of MODELS) {          // mean of the events
    const ss = evs.map((ev) => d.events[ev][src]?.[kind]).filter(Boolean);
    if (ss.length !== evs.length) continue;
    const avg = (lab, m) => ss.reduce((a, s) => a + s[lab][m], 0) / ss.length;
    rows.push({ mean: true, src, kind, main, s: { standard: { auc: avg("standard", "auc"), top20: avg("standard", "top20"), ap: avg("standard", "ap") },
      lowland: { auc: avg("lowland", "auc") } } });
  }
  $("kal-table").replaceChildren(table([
    { label: "Event", render: (r) => (r.mean ? el("b", {}, _t("Mean of {n} events", { n: evs.length })) : (() => { const sp = el("span", {}, name(r.ev)); if (r.hard) sp.appendChild(el("small", {}, _t(" · hard case"))); return sp; })()) },
    { label: "Model", render: (r) => (r.main ? el("b", {}, label(r.src, r.kind, true)) : label(r.src, r.kind)) },
    { label: "AUC", num: true, render: (r) => fmt(r.s.standard.auc) },
    { label: "Flooding in the watch zone", num: true, render: (r) => pct(r.s.standard.top20) },
    { label: "AP", num: true, render: (r) => fmt(r.s.standard.ap, 2) },
    { label: "AUC, lowland (HAND ≤ 15 m)", num: true, render: (r) => fmt(r.s.lowland.auc) },
  ], rows, { rowClass: (r) => (r.mean ? "best" : r.src === "demak_w1" ? "muted" : "") }));
  $("kal-note").textContent = _t("AUC 0.5 = guessing. Labels: the radar (E1) flood maps of the case studies, as in Phase 7c/7d. One flood per event, so differences under about 0.02 AUC can't be claimed.") +
    (d.skipped?.kalteng_2021 ? " " + _t("Central Kalimantan 2021 is not shown: its terrain layer could not be downloaded within the time limit.") : "");
}

// ------------------------------------------------------------------ new places vs remembering the first flood
const nvrState = { panels: [] };

function renderNvrPanel(d, kind) {
  const first = _tx(d.first || "wave 1"), second = _tx(d.second || "wave 2");
  const kinds = (d.kinds || ["cnn"]).filter((k) => d.cards[Object.keys(d.cards)[0]][k]);
  const main = kinds.includes(d.main) ? d.main : kinds[0];
  const sel = kinds.includes(kind) ? kind : main;
  nvrState.current = { d, kind: sel };
  const w = d.ensemble_cnn_weight;
  const tag = d.model_label ? `${mainTag()}: ${_tx(d.model_label)}` : mainTag();   // e.g. a region's history model
  const lab = (k) => `${potentialLabel(k, w)}${k === main ? ` · ${tag}` : ""}`;
  const cap = (x) => x[0].toUpperCase() + x.slice(1);
  const words = { first, second, First: cap(first), Second: cap(second) };
  $("nvr-title").textContent = _tx(d.title) || _t("Did it predict new places, or just remember {first}?", words);
  $("nvr-intro").textContent = _tx(d.intro) || "";
  $("nvr-notes").replaceChildren(...(d.notes || []).map((n) => el("li", {}, _tx(n))));
  $("nvr-notes").classList.toggle("hidden", !(d.notes || []).length);
  // model switch: the main model by default, the others to compare
  $("nvr-models").replaceChildren(...kinds.map((k) => {
    const b = el("button", { class: "small", "aria-pressed": String(k === sel) }, lab(k));
    b.onclick = () => renderNvrPanel(d, k);
    return b;
  }));
  $("nvr-w1").src = d.images.wave1; $("nvr-w2").src = d.images.wave2;
  $("nvr-risk").src = (d.risk_images && d.risk_images[sel]) || d.images.risk;
  $("nvr-cap-w1").textContent = _t("{First} flood ({d1} vs {d0}): the training data", { ...words, d1: dayLabel(d.wave1_date), d0: dayLabel(d.baseline_date) });
  const trained = /\(([^)]*)\)/.exec(_tx(d.model) || "");
  $("nvr-cap-risk").textContent = _t("Flood potential · {label}", { label: lab(sel) }) + (trained ? ` (${trained[1]})` : "");
  $("nvr-cap-w2").textContent = _t("{Second} flood ({d2} vs {d0}): {new} new, {again} again", { ...words, d2: dayLabel(d.wave2_date),
    d0: dayLabel(d.second_baseline_date || d.baseline_date), new: km2(d.cells.new_km2, 0), again: km2(d.cells.repeat_km2, 0) });
  $("nvr-lg-1").textContent = _t("flooded in {first}", words);
  $("nvr-lg-2").textContent = _t("{second}: flooded again (also in {first})", words);
  $("nvr-lg-3").textContent = _t("{second}: new flooding (dry in {first})", words);
  const cards = Object.values(d.cards).sort((a, b) => b.frac - a.frac).map((c) => {
    const box = el("article", { class: "card" });
    const zone = pct(c.frac);
    box.appendChild(el("h3", {}, _t("Top-{zone} zone · {label}", { zone, label: potentialLabel(sel, w) })));
    const rows = [
      [_t("of the {second} new flooding fell in the zone", words), "new_flood_captured", _t("random map: {zone}", { zone })],
      [_t("of the zone stayed dry in {first} (the model's guesses for new places)", words), "dry_share", ""],
      [_t("of those dry-in-{first} cells flooded in {second}", words), "hit_rate", _t("chance: {p}", { p: pct(c[sel].base_rate) })],
    ];
    box.appendChild(table([
      { label: "", render: (r) => r[0] },
      { label: lab(sel), num: true, render: (r) => pct(c[sel][r[1]]) },
      { label: "Memorizer", num: true, render: (r) => pct(c.memorizer[r[1]]) },
      { label: "", render: (r) => (r[2] ? el("small", {}, r[2]) : null) },
    ], rows));
    return box;
  });
  $("nvr-cards").replaceChildren(...cards);
  const t20 = d.cards.top20 || Object.values(d.cards)[0];
  $("nvr-sentence").textContent = _t("Of the areas {model} rated most at risk (top 20%) that stayed dry in {first}, {hit} flooded in {second} ({base} expected by chance). The memorizer, which simply marks where {first} flooded, can only guess new places at random ({memo}).", {
    ...words, model: potentialLabel(sel, w) + (sel === main ? ` (${tag})` : ""), hit: pct(t20[sel].hit_rate),
    base: pct(t20[sel].base_rate), memo: pct(t20.memorizer.hit_rate) });
  $("nvr-rule").textContent = _t("The memorizer is the {first} flood map used as the prediction. {rule} Row a uses the cells scored for new flooding (cells that flooded again are left out). Model: {model}; no retraining. {km} of new flooding ({cells} cells of 30 m).", {
    ...words, rule: _tx(d.rule), model: _tx(d.model), km: km2(d.cells.new_km2, 0), cells: num(d.cells.new) });
  renderNvrSubsets(d, lab, main, words);
  [...$("nvr-tabs").children].forEach((b) => b.setAttribute("aria-selected", String(b.dataset.key === d.event)));
}

// all / repeated / new flooding: the panel's model (main first), the memorizer, and a comparison model if any
function renderNvrSubsets(d, lab, main, words) {
  const box = $("nvr-subsets-box");
  box.classList.toggle("hidden", !d.subsets);
  if (!d.subsets) return;
  const who = d.model_label ? ` (${_tx(d.model_label)})` : "";
  const kinds = [main, ...(d.kinds || []).filter((k) => k !== main)];
  const SUB = { all: _t("all flooding"), repeat: _t("flooded again (also in {first})", words),
    new: _t("new flooding (dry in {first})", words) };
  const rows = [];
  for (const sub of ["all", "repeat", "new"]) {
    const t = d.subsets[sub];
    if (!t) continue;
    const n = _t("{subset} · {cells} cells, {km}", { subset: SUB[sub], cells: num(t.flooded_cells), km: km2(t.flooded_km2, 0) });
    kinds.forEach((k) => t[k] && rows.push({ sub: n, model: lab(k) + (k === main ? "" : who), ...t[k], main: k === main }));
    if (t.memorizer) rows.push({ sub: n, model: _t("Memorizer ({first} flood map)", words), ...t.memorizer });
    const c = d.compare?.subsets?.[sub]?.ensemble;
    if (c) rows.push({ sub: n, model: `${_tx(d.compare.label)}: ${potentialLabel("ensemble", d.ensemble_cnn_weight)}`, ...c, compare: true });
  }
  const f = (v, dg = 3) => (v == null ? "–" : fmt(v, dg));
  const p = (v) => (v == null ? "–" : pct(v, 1));
  $("nvr-subsets").replaceChildren(table([
    { label: "Flooding", render: (x) => x.sub },
    { label: "Model", render: (x) => x.model },
    { label: "AUC", num: true, render: (x) => f(x.auc) },
    { label: "Top 20%", num: true, render: (x) => p(x.capture20) },
    { label: "Top 10%", num: true, render: (x) => p(x.capture10) },
    { label: "AP", num: true, render: (x) => f(x.ap, 3) },
  ], rows, { rowClass: (x) => (x.main ? "best" : x.compare ? "muted" : "") }));
}

async function renderNewVsRepeat() {
  const getJSON = (p) => fetch(p).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const index = (await getJSON("assets/new_vs_repeat_panels.json")) || [{ key: "demak_2024", tab: "Demak 2024", json: "demak_new_vs_repeat.json" }];
  nvrState.panels = (await Promise.all(index.map(async (i) => ({ ...i, data: await getJSON(`assets/${i.json}`) })))).filter((p) => p.data);
  if (!nvrState.panels.length) return;
  $("nvr").classList.remove("hidden");
  const tabs = $("nvr-tabs");
  tabs.replaceChildren(...nvrState.panels.map((p) => {
    const b = el("button", { role: "tab", "data-key": p.data.event }, _tx(p.tab));
    b.onclick = () => renderNvrPanel(p.data, nvrState.current?.kind);
    return b;
  }));
  tabs.classList.toggle("hidden", nvrState.panels.length < 2);
  renderNvrPanel(nvrState.panels[0].data);
}

// ------------------------------------------------------------------ test a new area
const STAGE_LABEL = _tr({
  load_e1: "Load radar model (E1, 3 seeds)", load_susceptibility: "Load susceptibility models",
  validate: "Check the input files", resample: "Line up the landscape layers with the radar grid",
  water_flood: "Radar water, flood date (E1)", water_before: "Radar water, before the flood (E1)",
  flood_map: "New water − permanent − before, HAND filter", susceptibility: "Flood potential (CNN 3 seeds, LR, ensemble)",
  score: "Score against the radar flood", write: "Write the GeoTIFFs", render: "Draw the maps", total: "Total",
});
const regionState = { list: [] };
// labels of the three potential maps; which one is the main model comes from the data (src.susceptibility.MAIN_MAP)
const POTENTIAL_KINDS = ["ensemble", "cnn", "logreg"];
function potentialLabel(kind, weight) {
  const w = weight == null ? 0.5 : weight;
  return { ensemble: _t("Ensemble (CNN + LR, {a}/{b})", { a: Math.round(100 * w), b: Math.round(100 * (1 - w)) }), cnn: "CNN",
    logreg: _t("Logistic regression") }[kind] || kind;
}
const MAIN_TAG_EN = "main model";
const mainTag = () => _t(MAIN_TAG_EN);

function renderRegion(r) {
  const a = r.areas_km2, m = r.region_meta || {};
  // history rule: this area's own model (trained on its earlier flood) is the main model, the general one beside it
  const hist = r.susceptibility_model?.history ? r.susceptibility_model.label : null;
  const MAIN = hist ? `${mainTag()}: ${_tx(hist)}` : mainTag();
  $("rg-body").classList.remove("hidden");
  $("rg-hand").textContent = r.hand_max_m;
  $("rg-meta").textContent = [_tx(m.title), m.flood_date && _t("flood date {d}", { d: m.flood_date }),
    m.before_date ? _t("before {d}", { d: m.before_date }) : _t("no pre-flood scene"), _tx(r.permanent_water_source),
    _t("{w} × {h} px at 10 m", { w: r.shape_10m[1], h: r.shape_10m[0] })].filter(Boolean).join(" · ");
  $("rg-trained").textContent = m.trained_here
    ? _t("The susceptibility models were trained on Demak wave 1 (8 Feb breach). This run scores them on wave 2 ({d}), a test in time but not in space, because the models have already seen this landscape.", { d: m.flood_date ? dayLabel(m.flood_date) : _t("wave 2") })
    : (hist ? _t("Model: {label}.", { label: _tx(hist) }) + ` ${_tx(m.history_model?.rule) || ""} ` : "") + (_tx(m.notes) || "");
  $("rg-trained").classList.toggle("hidden", !$("rg-trained").textContent);
  $("rg-new").textContent = km2(a.new_water_hand_km2, 0);
  $("rg-new-raw").textContent = km2(a.new_water_km2, 0);
  $("rg-new-raw").nextElementSibling.textContent =
    _t("new flood water before the HAND filter ({km} dropped)", { km: km2(a.removed_by_hand_km2, 1) });
  const w = r.susceptibility_model?.ensemble_cnn_weight;
  const main = r.main_map && r.images[`risk_${r.main_map}`] ? r.main_map : "cnn";
  const mainLabel = `${potentialLabel(main, w)} · ${MAIN}`;
  $("rg-zone").textContent = km2(r.zone_km2[main], 0);
  $("rg-zone-lab").textContent = _t("watch zone: the 20% of land rated most at risk by {model} ({tag})", { model: potentialLabel(main, w), tag: MAIN });
  $("rg-capture").textContent = r.scores ? pct(r.scores[main].capture20) : "–";
  $("rg-capture-lab").textContent = _t("flooding in the watch zone ({model}; a random pick: 20%)", { model: potentialLabel(main, w) });
  $("rg-big-auc").textContent = r.scores ? fmt(r.scores[main].auc) : "–";
  $("rg-big-zone").textContent = r.scores ? pct(r.scores[main].capture20) : "–";
  const ex = RG_EXAMPLES.find((x) => x.name === r.region);
  $("rg-area").textContent = ex ? `${_t(ex.area)} · ${_t(ex.date)}` : _tx(m.short || m.title || r.region);
  $("rg-badge").textContent = _tx(r.susceptibility_model?.label) || mainTag();
  $("rg-main-img").src = r.images[`risk_${main}`];
  const small = ex?.cmp ? { auc: ex.cmp.auc, label: _t(ex.cmp.label) }
    : r.compare?.scores?.[main] ? { auc: r.compare.scores[main].auc, label: _t("Demak-only model") } : null;
  $("rg-cmp").textContent = small ? fmt(small.auc) : "–";
  $("rg-cmp-lab").textContent = small ? small.label : "";
  $("rg-cmp").parentElement.classList.toggle("hidden", !small);
  document.querySelectorAll("#rg-examples .ex-card").forEach((b) => b.classList.toggle("selected", b.dataset.region === r.region));
  const cmp = r.compare?.scores?.[main];
  $("rg-say").replaceChildren();
  if (r.scores) $("rg-say").innerHTML = _t("of the flood fell in the <b>watch zone</b>, the 20% of the area rated most at risk by the model. A random pick: 20%.");
  else $("rg-say").textContent = _t("No flooded cells in the radar map, so there is nothing to score.");
  $("rg-say").dataset.long = r.scores ? _t("{cap} of the real flood fell in the watch zone of {model}, {x}× what a random pick would hold.", {
    cap: pct(r.scores[main].capture20), model: _tx(r.susceptibility_model?.label) || mainTag(), x: dec((r.scores[main].capture20 / 0.2).toFixed(1)) }) +
    (cmp ? " " + _t("{label}: AUC {auc}, {cap} in its watch zone.", { label: _tx(r.compare.label), auc: fmt(cmp.auc), cap: pct(cmp.capture20) }) : "")
    : "";
  if ($("rg-say").dataset.long) $("rg-meta").textContent += ` · ${$("rg-say").dataset.long}`;
  const warn = $("rg-warn");
  warn.replaceChildren(...(r.warnings || []).map((w) => el("li", {}, _tx(w))));
  warn.classList.toggle("hidden", !(r.warnings || []).length);
  $("rg-im-flood").src = r.images.flood;
  // potential maps: the main model first, the other two beside it for comparison
  const order = [main, ...POTENTIAL_KINDS.filter((k) => k !== main)];
  const panels = $("rg-im-flood").closest(".rg-panels");
  order.forEach((k) => {
    const img = $(`rg-im-${k}`), fig = img.closest("figure");
    img.src = r.images[`risk_${k}`] || "";
    fig.classList.toggle("hidden", !r.images[`risk_${k}`]);
    $(`rg-cap-${k}`).textContent = _t("Flood potential · {label}", { label: potentialLabel(k, w) + (k === main ? ` · ${MAIN}` : "") });
    panels.appendChild(fig);
  });
  $("rg-a").src = r.images[`risk_${main}`]; $("rg-b").src = r.images.flood;
  $("rg-tag-a").textContent = _t("potential: {label}", { label: mainLabel });
  if (r.scores) {
    const s = r.scores;
    $("rg-scores").replaceChildren(table([
      { label: "Model", render: (x) => x.label },
      { label: "AUC", num: true, render: (x) => fmt(x.auc) },
      { label: "Flooding in the watch zone", num: true, render: (x) => pct(x.capture20) },
      { label: "AP", num: true, render: (x) => fmt(x.ap, 2) },
    ], [
      ...order.filter((k) => s[k]).map((k) => ({ label: `${potentialLabel(k, w)}${k === "cnn" ? _t(" (3 seeds)") : ""}` +
        `${k === main ? ` · ${MAIN}` : ""}`, ...s[k], main: k === main })),
      ...(r.compare?.scores ? order.filter((k) => r.compare.scores[k]).map((k) => ({
        label: `${_tx(r.compare.label)}: ${potentialLabel(k, w)}${k === "cnn" ? _t(" (3 seeds)") : ""}`, ...r.compare.scores[k],
        compare: true })) : []),
      { label: _t("Random map"), auc: 0.5, capture20: 0.2, ap: s.cnn.base_rate },
    ], { rowClass: (x) => (x.main ? "best" : x.compare ? "muted" : "") }));
    $("rg-score-note").classList.remove("hidden");
  } else {
    $("rg-scores").replaceChildren(el("p", { class: "note" }, _t("No flooded cells in the radar map, so there is nothing to score.")));
  }
  const t = r.timings_s || {};
  const rows = Object.keys(STAGE_LABEL).filter((k) => k in t).map((k) => ({ k, s: t[k] }));
  $("rg-times").replaceChildren(table([
    { label: "Step", render: (x) => STAGE_LABEL[x.k] },
    { label: "Time", num: true, render: (x) => (x.k.startsWith("load") && x.s < 0.005 ? _t("already in memory")
      : x.s < 1 ? `${Math.round(x.s * 1000)} ms` : `${fmt(x.s, 1)} s`) },
  ], rows, { rowClass: (x) => (x.k === "total" ? "best" : "") }));
  $("rg-time-note").textContent = (r.cached
    ? _t("Shown from the saved result (read in {ms} ms). The times above are from the run that made it. ", { ms: Math.round(r.cache_ms) })
    : "") + _t("Measured on {device}.", { device: String(r.device).toUpperCase() + (state.status?.gpu ? ` (${state.status.gpu})` : "") });
  $("rg-dl").href = r.download; $("rg-dl").classList.remove("hidden");
}

async function runRegion(refresh = false) {
  const name = $("rg-select").value;
  if (!name) return;
  $("rg-run").disabled = $("rg-refresh").disabled = true;
  setMsg("rg-msg", refresh ? _t("Running everything again…") : _t("Running… (about 20 s the first time; then the result is saved)"));
  try {
    const r = await api("/api/region/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, refresh }) });
    renderRegion(r);
    setMsg("rg-msg", r.cached ? _t("Saved result.") : _t("Done in {s} s.", { s: fmt(r.timings_s.total, 1) }));
    const it = regionState.list.find((x) => x.name === name); if (it) it.cached = true;
  } catch (e) {
    setMsg("rg-msg", _tx(e.message), true);
  } finally {
    $("rg-run").disabled = $("rg-refresh").disabled = false;
  }
}

async function setupRegions() {
  bindCompare("rg-view", "rg-slider");
  let list = [];
  try { list = await api("/api/regions"); } catch (e) { setMsg("rg-msg", _tx(e.message), true); return; }
  regionState.list = list;
  if (!list.length) { setMsg("rg-msg", _t("No prepared areas: add data/regions/<name>/region.json.")); return; }
  // regular areas first; cautionary cases (labels that are not really flood) in their own group at the bottom
  const regular = list.filter((r) => !r.cautionary), caution = list.filter((r) => r.cautionary);
  regular.forEach((r) => $("rg-select").appendChild(el("option", { value: r.name }, _tx(r.short || r.title || r.name))));
  caution.forEach((r) => {
    const g = el("optgroup", { label: _tx(r.cautionary_label) || _t("Cautionary case") });
    g.appendChild(el("option", { value: r.name }, _tx(r.short || r.title || r.name)));
    $("rg-select").appendChild(g);
  });
  $("rg-run").disabled = $("rg-refresh").disabled = false;
  $("rg-run").onclick = () => runRegion(false);
  $("rg-refresh").onclick = () => runRegion(true);
  $("rg-select").onchange = () => { const it = list.find((x) => x.name === $("rg-select").value); if (it?.cached) runRegion(false); };
  setupRegionExamples(list);
  // open on the first example (if its result is saved), so the page shows a result without waiting
  const first = list.find((x) => x.name === RG_EXAMPLES[0].name) || list[0];
  $("rg-select").value = first.name;
  if (first.cached) runRegion(false);
}

// ------------------------------------------------------------------ does more data help?
async function renderMoreData() {
  const d = await fetch("assets/more_data_summary.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!d) return;
  $("more-data").classList.remove("hidden");
  const three = d.three_areas, pek = three.find((x) => x.test.startsWith("Pekalongan")), dem = three.find((x) => x.test.startsWith("Demak"));
  const pts = [
    _t("Adding a second area helped the CNN in {a} of {b} tests in new places. The three-area model (Demak w1 + Cirebon + Karawang) was best in Pekalongan (CNN {p0} → {p1}), but did not help with Demak's own wave 2 ({d0} → {d1}), perhaps because the much larger Karawang area dominates the training data.", {
      a: d.improved_place_tests, b: d.place_tests, p0: fmt(pek.cnn_main), p1: fmt(pek.cnn_three), d0: fmt(dem.cnn_main), d1: fmt(dem.cnn_three) }),
    _t("Local history helps: a CNN trained on Cirebon's January flood predicted December's new flooding better than the Demak CNN ({a} → {b}).", {
      a: fmt(d.local_history.cnn_main_new), b: fmt(d.local_history.cnn_local_new) }),
    _t("Rice-field labels hurt: without them, the CNN trained on Demak + Cirebon went from {a} to {b} in Karawang.", {
      a: fmt(d.rice_labels.cnn_with_rice), b: fmt(d.rice_labels.cnn_without_rice) }),
  ];
  $("md-points").replaceChildren(...pts.map((t) => el("li", {}, t)));
  const best = (r) => Math.max(r.cnn, r.logreg, r.ensemble);
  const cell = (r, k) => { const sp = el("span", {}, fmt(r[k])); if (r[k] === best(r)) sp.style.fontWeight = "650"; return sp; };
  $("md-six").replaceChildren(table([
    { label: "Test flood (main model, trained on Demak wave 1)", render: (r) => _tx(r.test) },
    { label: `${potentialLabel("ensemble", 0.5)} · ${mainTag()}`, num: true, render: (r) => cell(r, "ensemble") },
    { label: "CNN", num: true, render: (r) => cell(r, "cnn") },
    { label: "Logistic regression", num: true, render: (r) => cell(r, "logreg") },
  ], d.six));
  $("md-more").replaceChildren(table([
    { label: "Test flood", render: (r) => _tx(r.test) },
    { label: "Trained on", render: (r) => _tx(r.train) },
    { label: "CNN: Demak w1 → more", num: true, render: (r) => `${fmt(r.cnn_main)} → ${fmt(r.cnn_more)}` },
    { label: "Logistic regression: Demak w1 → more", num: true, render: (r) => `${fmt(r.lr_main)} → ${fmt(r.lr_more)}` },
  ], [...d.more_areas, ...d.three_areas.map((x) => ({ test: x.test, train: "Demak w1 + Cirebon + Karawang",
    cnn_main: x.cnn_main, cnn_more: x.cnn_three, lr_main: x.lr_main, lr_more: x.lr_three }))]));
}

// ------------------------------------------------------------------ chosen examples (three per feature; the full lists stay in "See all")
// Chips: E1 per_chip_test.csv, mean of 3 seeds (outputs/web_redesign_log.md says why each was chosen).
const TRY_EXAMPLES = [
  { chip: "Nigeria_812045", title: "Big flood", story: "A river overflowed widely. Radar finds almost all of it." },
  { chip: "Paraguay_271769", title: "Small ponding", story: "Small patches of water are still hard for radar to see." },
  { chip: "Paraguay_913449", title: "Radar wins", story: "Optical is blocked, radar still finds the water." },
];
const UP_EXAMPLES = [
  { file: "demak_2024_09feb_s1_crop.tif", area: "Demak, Central Java", short: "Demak", pill: "Demak · Feb 2024", event: "demak_2024", date: "9 Feb 2024", story: "Wulan river embankment flood, Central Java." },
  { file: "cirebon_2025_01_s1_crop.tif", area: "Cirebon, West Java", short: "Cirebon", pill: "Cirebon · Jan 2025", event: "cirebon_2025", date: "18 Jan 2025", story: "The coastal plain of West Java." },
  { file: "kalsel_2021_21jan_s1_crop.tif", area: "South Kalimantan", short: "South Kalimantan", pill: "South Kalimantan · Jan 2021", event: "kalsel_2021", date: "21 Jan 2021", story: "South Kalimantan's biggest flood in decades." },
];
// cmp: the comparison under the big number. Demak's is the combined model without Demak (LORO), Ensemble AUC on
// the held-out 16 Mar wave (docs/findings.md, Phase 9 E1); the others use the run's own Demak w1 comparison.
const RG_EXAMPLES = [
  { name: "demak_2024_16mar", kicker: "Has a history", area: "Demak", date: "Mar 2024", story: "Learned from the February flood, predicted for the March flood.",
    cmp: { auc: 0.858, label: "combined model without Demak (LORO)" } },
  { name: "ngawi_madiun_2025_03", kicker: "New area", area: "Ngawi", date: "Mar 2025", story: "Hilly land the model has never seen." },
  { name: "kalsel_2021", kicker: "Another island", area: "South Kalimantan", date: "Jan 2021", story: "Learned in Java, used in Kalimantan." },
];

function exCard({ title, sub, story, small, button, onClick, buttons }) {
  const c = el("article", { class: "ex-card" });
  c.appendChild(el("h3", {}, title));
  if (sub) c.appendChild(el("p", { class: "ex-sub" }, sub));
  c.appendChild(el("p", { class: "ex-story" }, story));
  if (small) c.appendChild(el("p", { class: "ex-small" }, small));
  const list = buttons || [{ text: button, onClick }];
  const row = el("div", { class: "ex-buttons" });
  list.forEach((x, i) => {
    const b = el("button", { class: i === 0 ? "primary" : "", type: "button" }, x.text);
    b.onclick = x.onClick;
    row.appendChild(b);
  });
  c.appendChild(row);
  return c;
}

function pickCard({ kicker, title, story, tone, data, onClick }) {
  const b = el("button", { class: `ex-card pick ${tone || ""}`, type: "button", ...data });
  if (kicker) b.appendChild(el("span", { class: "ex-kicker" }, kicker));
  b.appendChild(el("h3", {}, title));
  b.appendChild(el("p", { class: "ex-story" }, story));
  b.onclick = onClick;
  return b;
}

// Never-seen chips (Phase 12): chosen from the answer keys only, before any score (scripts/phase12_unseen.py)
const UNSEEN_EXAMPLES = [
  { chip: "Bolivia_129334", title: "Bolivia · big flood", story: "A flood the dataset holds out entirely: radar finds most of it." },
  { chip: "Bolivia_60373", title: "Bolivia · ponding", story: "A typical Bolivia chip: scattered patches of water." },
  { chip: "Ghana_866994", title: "Other country", story: "A leftover chip from another flood, mostly water." },
  { chip: "Paraguay_36015", title: "Not flooded", story: "No water in the answer key: does the model stay quiet?" },
];
const isUnseen = () => state.source === "unseen";
const groupBadge = (c) => (c.group === "bolivia" ? _t("Bolivia — whole event held out") : _t("Leftover chip"));

function setupTryExamples() {
  const byId = Object.fromEntries(state.chips.map((c) => [c.id, c]));
  const list = isUnseen() ? UNSEEN_EXAMPLES : TRY_EXAMPLES;
  $("try-examples").replaceChildren(...list.filter((x) => byId[x.chip]).map((x) =>
    pickCard({ kicker: isUnseen() ? groupBadge(byId[x.chip]) : null, title: _t(x.title), story: _t(x.story), tone: "blue",
      data: { "data-chip": x.chip }, onClick: async () => {
        await selectChip(byId[x.chip]);
        $("exp-select").value = "e1_unet_s1";
        await onRun();
      } })));
}

// "Test chips (30)" | "Never seen (45)": the same panel, models and Compare all, on another chip list
function setSource(src) {
  if (src === "unseen" && !state.unseen) return;
  state.source = src;
  state.chips = src === "unseen" ? state.unseen.chips : state.testChips;
  document.querySelectorAll("#src-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.src === src)));
  const sel = $("f-country"), keep = sel.firstElementChild;
  sel.replaceChildren(keep, ...[...new Set(state.chips.map((c) => c.country))].sort().map((c) => el("option", { value: c }, c)));
  sel.value = "";
  ["unseen-summary", "unseen-rule"].forEach((id) => $(id).classList.toggle("hidden", src !== "unseen"));
  setupTryExamples();
  renderChipList();
  const ex = (src === "unseen" ? UNSEEN_EXAMPLES : TRY_EXAMPLES).map((x) => state.chips.find((c) => c.id === x.chip)).find(Boolean);
  if (ex) selectChip(ex);
}

async function setupSources() {
  state.testChips = state.chips;
  state.source = "test";
  const d = await fetch("assets/unseen_chips.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!d) { $("src-tabs").classList.add("hidden"); return; }
  state.unseen = d;
  const g = d.e1_groups, e1 = (state.results?.experiments || []).find((e) => e.id === "e1_unet_s1");
  $("unseen-summary").textContent = _t("All never-seen chips, E1: IoU {all} ({n} chips) · Bolivia {bol} ({nb}) · leftover chips {left} ({nl}) · our test chips {test}.", {
    all: fmt(g.All.iou), n: g.All.n_chips, bol: fmt(g.Bolivia.iou), nb: g.Bolivia.n_chips, left: fmt(g.Leftover.iou), nl: g.Leftover.n_chips,
    test: e1 ? fmt(e1.test_iou) : fmt(0.519) });
  document.querySelectorAll("#src-tabs button").forEach((b) => { b.onclick = () => setSource(b.dataset.src); });
}

// Whole-area view of an upload example: full-box E1 maps made offline (scripts/make_whole_area_views.py), same box,
// colours and km² as Case studies and Test a new area. No prediction runs here.
// One water colour in every tab: all water #2F65A3; on the new-flood tab the water already there is that blue at
// 25% opacity (pre-blended in the PNG), new flood water brick. Receded water is hidden unless ticked.
const WA_TABS = ["before", "during", "new"];
const wa = { byFile: {}, cur: null, view: "new", receded: false };
const evDayLong = (iso) => `${dayLabel(iso)} ${iso.slice(0, 4)}`;
const sideKm = (a) => `${num(a[0], 0)} × ${num(a[1], 0)} km`;

function waLegend(v, st = wa) {
  const c = v.colors || {};
  const items = st.view === "new" ? [[c.new, "flood water"]] : [[c.water, "water"]];
  if (st.view === "new" && st.receded) items.push([c.receded, "receded water: wet before, dry during (not counted as flood)"]);
  return items;
}

// One "Real floods" card: p = id prefix ("wa" for the card in Real floods, "pw" for its copy in the radar-pair
// mode), st = {cur, view, receded}, head = {area, titles: {before, during, new}}.
function renderWaCard(p, st, head) {
  const v = st.cur;
  const q = (id) => $(`${p}-${id}`);
  const isNew = st.view === "new";
  q("area").textContent = head.area;
  q("title").textContent = head.titles[st.view];
  const big = { before: v.before_water_km2, during: v.all_water_km2, new: v.new_flood_km2 }[st.view];
  q("big").textContent = km2(big, 0);
  q("big").classList.toggle("accent", isNew);
  q("big-lab").textContent = "";
  const small = [[_t("before"), v.before_water_km2], [_t("during"), v.all_water_km2], [_t("new flood water"), v.new_flood_km2]]
    .filter((_, i) => WA_TABS[i] !== st.view).map(([t, k]) => `${t}: ${km2(k, 0)}`);
  if (isNew && st.receded) small.push(`${_t("receded water")}: ${km2(v.receded_km2, 1)}`);
  q("small").textContent = small.join(" · ");
  const radar = st.view === "before" ? (v.images.radar_before || v.images.radar) : v.images.radar;
  q("a").classList.toggle("hidden", !radar);
  if (radar) q("a").src = radar;
  q("b").src = v.images[st.view];
  q("c").src = v.images.receded;
  q("c").classList.toggle("hidden", !(isNew && st.receded));
  q("rec-wrap").classList.toggle("hidden", !isNew);
  q("rec").checked = st.receded;
  q("tag").textContent = { before: _t("before the flood"), during: _t("all water"), new: _t("new flood water") }[st.view];
  q("say").textContent = {
    before: _t("Water that was already there before the flood: sea, rivers, fish ponds, wet rice fields."),
    during: _t("All water during the flood, including water that was already there."),
    new: _t("Places that were dry and then flooded. This is the flood's extent."),
  }[st.view];
  document.querySelectorAll(`#${p}-tabs button`).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.v === st.view)));
  q("legend").replaceChildren(...waLegend(v, st).map(([c, t]) => {
    const li = el("li"); const i = el("i"); i.style.background = c; i.style.border = "1px solid var(--grid)";
    li.appendChild(i); li.appendChild(document.createTextNode(_t(t))); return li;
  }));
}

function renderWhole() {
  const v = wa.cur;
  if (!v) return;
  const x = UP_EXAMPLES.find((e) => e.file === v.sample) || {};
  const date = _t(x.date), before = evDayLong(v.before_date);
  renderWaCard("wa", wa, { area: _t(x.area), titles: { before: `${_t(x.short)} · ${before}`, during: `${_t(x.short)} · ${date}`,
    new: `${_t(x.short)} · ${before} → ${date}` } });
  $("wa-meta").textContent = _t("Whole box {size} ({w} × {h} px at 10 m). Before: {before}; during: {date}.",
    { size: sideKm(v.box_km), w: v.box_px[1], h: v.box_px[0], before, date }) +
    (v.region_note === "wave1_is_training" ? " " + _t("Demak's 9 Feb flood (wave 1) is what the flood potential model learned from, so \"See flood potential\" opens the next flood in the same box, 16 Mar 2024.") : "");
  document.querySelectorAll("#wa-pills button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.file === v.sample)));
}

// The one-page flood report of the open card. The report itself is Indonesian in both languages; the text comes
// from /api/report (saved beforehand, no LLM runs here) and is inserted with textContent.
const rep = { open: false, event: null };
function reportNode(r) {
  const box = document.createDocumentFragment();
  box.appendChild(el("h3", { class: "rep-title" }, r.title));
  box.appendChild(el("p", { class: "rep-by", lang: I18N.lang }, r.written_by === "llm"
    ? _t("Worded by AI ({model}, SAP generative AI hub). All figures come from this project's maps and were checked automatically against them.", { model: r.model })
    : _t("Automatic report with fixed sentences, no AI. All figures come from this project's maps.")));
  if (!isID()) box.appendChild(el("p", { class: "note", lang: "en" }, _t("The report is available in Indonesian only.")));
  box.appendChild(el("h4", {}, "Ringkasan"));
  box.appendChild(el("p", { class: "rep-sum" }, r.summary));
  r.sections.forEach((s) => {
    const part = el("section", { class: "rep-part" });
    part.appendChild(el("h4", {}, s.title));
    const ul = el("ul", s.title === "Angka utama" ? { class: "rep-nums" } : {});
    s.items.forEach((x) => {
      const li = el("li"), i = x.lastIndexOf(": ");
      if (s.title === "Angka utama" && i > 0) { li.appendChild(el("span", {}, x.slice(0, i))); li.appendChild(el("b", {}, x.slice(i + 2))); }
      else li.textContent = x;
      ul.appendChild(li);
    });
    part.appendChild(ul); box.appendChild(part);
  });
  const news = el("aside", { class: "rep-news" });
  news.appendChild(el("h4", { lang: I18N.lang }, _t("From the news, not from the satellite")));
  news.appendChild(el("p", {}, `${r.context.text} (${r.context.source})`));
  news.appendChild(el("p", { class: "note", lang: I18N.lang }, _t("Added by hand for this event. It was not given to the report writer.")));
  box.appendChild(news);
  return box;
}
function closeReport() {
  rep.open = false; rep.event = null;
  $("rep").classList.add("hidden"); $("rep").replaceChildren(); setMsg("rep-msg", ""); $("rep-msg").classList.add("hidden");
  $("rep-btn").textContent = _t("Show the flood report"); $("rep-btn").setAttribute("aria-expanded", "false");
}
async function openReport() {
  const event = wa.cur?.event;
  if (!event) return;
  rep.open = true; rep.event = event;
  $("rep-btn").textContent = _t("Hide the report"); $("rep-btn").setAttribute("aria-expanded", "true");
  try {
    const r = await api(`/api/report/${encodeURIComponent(event)}`);
    if (!rep.open || rep.event !== event) return;   // another flood was picked meanwhile
    const print = el("button", { class: "small rep-print", type: "button", lang: I18N.lang }, _t("Print or save as PDF"));
    print.onclick = () => printReport(r);
    $("rep").replaceChildren(reportNode(r), print);
    $("rep").classList.remove("hidden");
    $("rep").focus({ preventScroll: true });
    $("rep").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch {
    if (rep.event !== event) return;
    closeReport();
    setMsg("rep-msg", _t("The report couldn't be loaded. Check that the site's server is running."), true);
    $("rep-msg").classList.remove("hidden");
  }
}
function printReport(r) {
  const root = el("div", { id: "print-root", class: "rep", lang: "id" });
  root.appendChild(reportNode(r));
  document.body.appendChild(root);
  document.body.classList.add("printing-report");
  window.addEventListener("afterprint", () => { document.body.classList.remove("printing-report"); root.remove(); }, { once: true });
  window.print();
}

async function openRegion(name) {
  showPage("prediksi", $("region"));
  if ([...$("rg-select").options].some((o) => o.value === name)) {
    $("rg-select").value = name;
    await runRegion(false);
  }
}

function setupWhole() {
  bindCompare("wa-view", "wa-slider");
  document.querySelectorAll("#wa-tabs button").forEach((b) => { b.onclick = () => { wa.view = b.dataset.v; renderWhole(); }; });
  $("rep-btn").onclick = () => (rep.open ? closeReport() : openReport());
  $("wa-rec").onchange = () => { wa.receded = $("wa-rec").checked; renderWhole(); };
  $("wa-go").onclick = (e) => { e.preventDefault(); if (wa.cur) openRegion(wa.cur.region); };
}

async function setupUploadExamples() {
  let have = [];
  try { have = (await api("/api/samples")).map((x) => x.name); } catch { /* server offline */ }
  try { (await (await fetch("assets/whole_area.json")).json()).forEach((v) => { wa.byFile[v.sample] = v; }); } catch { /* no whole-area views */ }
  setupWhole();
  const run = async (x) => {
    try {
      const blob = await (await fetch(`/api/samples/${encodeURIComponent(x.file)}`)).blob();
      await predictFile(new File([blob], x.file, { type: "image/tiff" }));
      const v = wa.byFile[x.file];
      if (v) {
        $("up-loc-img").src = v.images.locator;
        $("up-loc-cap").textContent = _t("Red box: the quick crop, about {crop} ({px} px), inside the whole {area} box of about {box}. The crop is only {share} of the box.",
          { crop: sideKm(v.crop_km), px: `${v.crop_px[1]} × ${v.crop_px[0]}`, area: _t(x.area), box: sideKm(v.box_km), share: pct(v.crop_share_of_box, 0) });
        $("up-loc").classList.remove("hidden");
      }
      $("up-result").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { setMsg("up-msg", _tx(e.message), true); }
  };
  const whole = (x) => {
    wa.cur = wa.byFile[x.file]; wa.receded = false;
    closeReport();
    renderWhole();
    if (x.event && state.events[x.event]) selectEvent(x.event);   // the case-study details below follow the pill
  };
  const shown = UP_EXAMPLES.filter((x) => have.includes(x.file) || wa.byFile[x.file]);
  $("wa-pills").replaceChildren(...shown.filter((x) => wa.byFile[x.file]).map((x) => {
    const b = el("button", { class: "pill", role: "tab", type: "button", "data-file": x.file }, _t(x.pill));
    b.onclick = () => whole(x);
    return b;
  }));
  $("up-examples").replaceChildren(...UP_EXAMPLES.filter((x) => have.includes(x.file)).map((x) => {
    const b = el("button", { class: "small", type: "button", title: _t("Sentinel-1 radar, 2 bands → E1") }, `${_t(x.short)} · ${_t(x.date)}`);
    b.onclick = () => run(x);
    return b;
  }));
  const first = shown.find((x) => wa.byFile[x.file]);
  if (first) { wa.view = "new"; whole(first); } else $("wa-result").classList.add("hidden");
  if (!$("up-examples").children.length) setMsg("up-msg", _t("no sample built; run python -m app.build_assets"), true);
}

function setupRegionExamples(list) {
  const by = Object.fromEntries(list.map((r) => [r.name, r]));
  $("rg-examples").replaceChildren(...RG_EXAMPLES.filter((x) => by[x.name]).map((x) =>
    pickCard({ kicker: _t(x.kicker), title: `${_t(x.area)} · ${_t(x.date)}`, story: _t(x.story), tone: "brick", data: { "data-region": x.name },
      onClick: async () => { $("rg-select").value = x.name; await runRegion(false); } })));
}

// ------------------------------------------------------------------ test your own area (/api/own, src/own_area.py)
// Examples: data/own_area_examples (scripts/make_own_area_examples.py). "reported" = the score already in
// docs/findings.md (Demak 16 Mar: Phase 7e; Brebes and Ngawi/Madiun 2025: the final test with the combined model).
const OWN_EXAMPLES = [
  { name: "demak_history", mode: "history", kicker: "Has a history", area: "Demak", date: "Feb → Mar 2024",
    story: "Learns from the February flood here on this laptop (a few minutes), then predicts the 16 March flood.", reported: 0.880 },
  { name: "brebes_new", mode: "new", kicker: "New area", area: "Brebes", date: "Feb 2024",
    story: "A final-test area: the combined model never saw it.", reported: 0.854 },
  { name: "ngawi_new", mode: "new", kicker: "New area", area: "Ngawi/Madiun", date: "Mar 2025",
    story: "Hilly land, unlike the eight training areas.", reported: 0.913 },
];
// one English template per src/own_area.py InputError / note code; {what} is translated too
const OWN_ERRORS = {
  size: "{what}: the file is {mb} MB; the limit is {max} MB",
  unreadable: "{what}: not a readable GeoTIFF",
  no_crs: "{what}: the file has no CRS; it must be EPSG:4326",
  crs: "{what}: CRS is {crs}; it must be EPSG:4326",
  res: "{what}: resolution is about {m} m; it must be about {want}",
  small: "{what}: {w}×{h} cells is too small (at least 32 × 32)",
  band_count: "{what}: {n} bands, expected 14 ({names})",
  band_count_missing: "{what}: {n} bands, expected 14; missing: {missing}",
  band_missing: "{what}: band names don't match; missing: {missing} (found instead: {extra})",
  band_order: "{what}: bands in the wrong order: band {i} is {got}, expected {want}",
  values: "{what}: a value is out of range ({detail})",
  change_bands: "{what}: {n} bands, expected 1 (0 dry, 1 water already there, 2 new flood water, 3 receded)",
  change_values: "{what}: values {bad} are not change classes (0, 1, 2, 3, 255 = NoData)",
  change_empty: "{what}: no dry (0) or new flood water (2) pixels",
  bounds: "{what}: covers a different area from the 14-feature file (edges differ by up to {cells} cells; at most 1 cell is allowed). Feature file: {a}; this file: {b} (W, S, E, N)",
  grids: "the two flood water maps are on different grids; export both from the same area",
  no_flood_train: "earlier flood map: no 30 m cell is flooded (at least half new flood water), so there is nothing to learn from",
  need_train: "'Has a flood history' needs the earlier flood map (the answer key the model learns from)",
  same_event: "The flood used to score the guess must differ from the flood the model learns from.",
  s1_bands: "{what}: {n} bands, expected 2 (VV, VH in dB)",
  no_crs_any: "{what}: the file has no CRS",
  s1_db: "{what}: VH has a median of {median}; expected decibels (about -30 to 0 dB)",
  pair_crs: "the two scenes have different CRS ({a} and {b})",
  pair_res: "the two scenes have different pixel sizes; export both at 10 m on the same grid",
  pair_area: "the two scenes cover different areas (edges differ by up to {px} pixels; at most 1 is allowed)",
  title_missing: "give the event a title, e.g. 'Demak flood wave 1 · Feb 2024'",
  title_long: "the title is longer than {max} characters",
  date_missing: "the {which} date is missing",
  date_order: "the date before the flood must be earlier than the flood date",
  no_aux: "No prepared area covers these scenes, so JRC permanent water and the HAND filter were not applied: water that is always there may count as new, and so may hill shadow.",
  unnamed: "The bands have no names, so they were read in the expected order ({names}).",
  resampled: "The 14-feature file was resampled (bilinear) onto the flood map's 30 m grid.",
  clip: "{share}% of the cells have {feat} outside the training range ({lo}–{hi}); it was clipped, so treat the map with extra caution.",
  no_flood_test: "The test flood map has no flooded 30 m cells, so the maps can't be scored.",
};
// the file names inside the messages (translated when shown, after the language file has loaded)
const ownWhat = (w) => ({ "14-feature file": _t("14-feature file"), "earlier flood map": _t("earlier flood map"),
  "test flood map": _t("test flood map"), "flood water map": _t("flood water map"), "radar before": _t("radar before"),
  "radar during": _t("radar during"), before: _t("before"), during: _t("during") }[w] || w);
const OWN_STAGES = {
  queued: "Waiting…", waiting: "Waiting for the GPU (another job is running)…", validate: "Checking the files…",
  logreg: "Training the logistic regression…", predict: "Making the flood-potential map…", score: "Scoring against the flood map…",
};
const own = { mode: "new", example: null, limits: { features: 200, change: 300 }, timer: null, features: [], fbounds: null };

function ownText(code, params, fallback) {
  const tpl = OWN_ERRORS[code];
  if (!tpl) return _tx(fallback);
  const p = { ...(params || {}) };
  if (p.what) p.what = ownWhat(p.what);
  if (p.which) p.which = ownWhat(p.which);
  if (p.want === "30 m" || p.want === "10 m") p.want = dec(p.want);
  return _t(tpl, p);
}

function setOwnMode(mode) {
  own.mode = mode;
  document.querySelectorAll("#own-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
  document.querySelectorAll("#own .own-mode").forEach((p) => p.classList.toggle("hidden", p.dataset.mode !== mode));
  $("own-row-train").classList.toggle("hidden", mode !== "history");
  document.querySelectorAll("#own-examples .ex-card").forEach((c) => c.classList.toggle("dim", c.dataset.mode !== mode));
  checkOwnSame();
}

async function setupOwn() {
  document.querySelectorAll("#own-tabs button").forEach((b) => { b.onclick = () => setOwnMode(b.dataset.mode); });
  setOwnMode("new");
  $("own-run").onclick = () => startOwnUpload();
  let info;
  try { info = await api("/api/own/examples"); } catch (e) {
    setMsg("own-msg", _t("model server offline: start python -m app.server to test your own area"), true);
    $("own-run").disabled = true;
    return;
  }
  own.limits = info.limits_mb || own.limits;
  own.features = info.features || [];
  setupOwnPickers();
  const by = Object.fromEntries(info.examples.map((x) => [x.name, x]));
  $("own-examples").replaceChildren(...OWN_EXAMPLES.filter((x) => by[x.name]?.available).map((x) => {
    const c = pickCard({ kicker: _t(x.kicker), title: `${_t(x.area)} · ${_t(x.date)}`, story: _t(x.story), tone: "brick",
      data: { "data-own": x.name, "data-mode": x.mode }, onClick: () => { setOwnMode(x.mode); startOwn({ example: x.name }); } });
    return c;
  }));
  if (!$("own-examples").children.length) $("own-examples").appendChild(el("p", { class: "note" },
    _t("No example files on this computer: run python scripts/make_own_area_examples.py")));
  setOwnMode(own.mode);
  $("own-dl").replaceChildren(...(info.downloads || []).map((d) => {
    const a = el("a", { class: "button ghost small", href: `/api/own/file/${encodeURIComponent(d.name)}`, download: d.name },
      `${d.name} (${num(d.mb, 1)} MB)`);
    return a;
  }));
}

function startOwnUpload() {
  const srcF = $("own-features-src").value, srcTr = $("own-train-src").value, srcTe = $("own-test-src").value;
  const f = srcF === "upload" ? $("own-features").files[0] : null;
  const hist = own.mode === "history";
  const tr = hist && srcTr === "upload" ? $("own-train").files[0] : null, te = srcTe === "upload" ? $("own-test").files[0] : null;
  const trainEvent = hist && srcTr !== "upload" ? srcTr : "", testEvent = srcTe !== "upload" ? srcTe : "";
  if (srcF === "upload" && !f) { setMsg("own-msg", _t("Choose the 14-feature file first."), true); return; }
  if (hist && !tr && !trainEvent) { setMsg("own-msg", ownText("need_train"), true); return; }
  if (hist && trainEvent && trainEvent === testEvent) { setMsg("own-msg", ownText("same_event"), true); return; }
  const checks = [[f, own.limits.features, "14-feature file"], [tr, own.limits.change, "earlier flood map"],
    [te, own.limits.change, "test flood map"]];
  for (const [file, max, what] of checks) {
    if (file && file.size > max * 1e6) {
      setMsg("own-msg", ownText("size", { what, mb: Math.round(file.size / 1e6), max }), true);
      return;
    }
  }
  startOwn({ features: f, featuresExample: srcF !== "upload" ? srcF : "", train: tr, test: te, trainEvent, testEvent });
}

// ---- pickers: the 14-feature file (upload or an example stack) and flood events from the event list
function setupOwnPickers() {
  const fs = $("own-features-src");
  fs.replaceChildren(el("option", { value: "upload" }, _t("Upload a file…")),
    ...own.features.map((f) => el("option", { value: f.name }, _t(f.label))));
  fs.onchange = () => { $("own-features").classList.toggle("hidden", fs.value !== "upload"); ownFeatureBounds(); };
  $("own-features").onchange = () => ownFeatureBounds();
  ["own-train-src", "own-test-src"].forEach((id) => {
    $(id).onchange = () => {
      $(id.replace("-src", "")).classList.toggle("hidden", $(id).value !== "upload");
      checkOwnSame();
    };
  });
  fs.onchange();
}

async function ownFeatureBounds() {
  const v = $("own-features-src").value;
  if (v !== "upload") {
    const f = own.features.find((x) => x.name === v);
    own.fbounds = f ? { bounds: f.bounds, res: f.res_deg } : null;
  } else {
    const file = $("own-features").files[0];
    own.fbounds = null;
    if (file) { try { own.fbounds = await tiffBounds(file); } catch { own.fbounds = null; } }
  }
  fillEventPickers();
}

// same area within one cell of the 14-feature file (src/events.py matches)
const sameArea = (a, b, cell) => a && b && a.every((x, i) => Math.abs(x - b[i]) <= cell + 1e-9);

function fillEventPickers() {
  const evs = eventsState.list || [];
  const fb = own.fbounds;
  const opts = (withNone, keep) => {
    const out = [];
    if (withNone) out.push(el("option", { value: "" }, _t("— none —")));
    evs.forEach((e) => {
      const ok = !fb || sameArea(e.bounds, fb.bounds, fb.res);
      const o = el("option", { value: e.id }, `${_tx(e.title)}${ok ? "" : ` (${_t("different area")})`}`);
      if (!ok) o.disabled = true;
      out.push(o);
    });
    out.push(el("option", { value: "upload" }, _t("or upload a file…")));
    return out;
  };
  [["own-train-src", false], ["own-test-src", true]].forEach(([id, none]) => {
    const sel = $(id), prev = sel.value;
    sel.replaceChildren(...opts(none));
    const still = [...sel.options].find((o) => o.value === prev && !o.disabled);
    if (still) sel.value = prev;
    else sel.value = [...sel.options].find((o) => !o.disabled && (none || o.value !== ""))?.value || "upload";
    $(id.replace("-src", "")).classList.toggle("hidden", sel.value !== "upload");
  });
  checkOwnSame();
}

function checkOwnSame() {
  if (!$("own-same")) return;
  const tr = $("own-train-src")?.value, te = $("own-test-src")?.value;
  const same = own.mode === "history" && tr && tr !== "upload" && tr === te;
  $("own-same").textContent = same ? ownText("same_event") : "";
  $("own-same").classList.toggle("hidden", !same);
}

// bounds [W, S, E, N] and pixel size of a GeoTIFF, from its tags (ModelPixelScale + ModelTiepoint), read in the browser
async function tiffBounds(file) {
  const buf = async (o, n) => new DataView(await file.slice(o, o + n).arrayBuffer());
  const h = await buf(0, 16);
  const le = h.getUint16(0) === 0x4949;
  const big = h.getUint16(2, le) === 43;
  const ifd = big ? Number(h.getBigUint64(8, le)) : h.getUint32(4, le);
  const cnt = big ? Number((await buf(ifd, 8)).getBigUint64(0, le)) : (await buf(ifd, 2)).getUint16(0, le);
  const esz = big ? 20 : 12, base = ifd + (big ? 8 : 2);
  const d = await buf(base, cnt * esz);
  const tags = {};
  for (let i = 0; i < cnt; i++) {
    const o = i * esz, tag = d.getUint16(o, le), type = d.getUint16(o + 2, le);
    const n = big ? Number(d.getBigUint64(o + 4, le)) : d.getUint32(o + 4, le);
    const vo = o + (big ? 12 : 8);
    if (tag === 256 || tag === 257) tags[tag] = type === 3 ? d.getUint16(vo, le) : d.getUint32(vo, le);
    if (tag === 33550 || tag === 33922) {
      const off = big ? Number(d.getBigUint64(vo, le)) : d.getUint32(vo, le);
      const v = await buf(off, 8 * n);
      tags[tag] = Array.from({ length: n }, (_, k) => v.getFloat64(8 * k, le));
    }
  }
  const [sx, sy] = tags[33550], tp = tags[33922], w = tags[256], hgt = tags[257];
  const west = tp[3] - tp[0] * sx, north = tp[4] + tp[1] * sy;
  return { bounds: [west, north - hgt * sy, west + w * sx, north], res: sx };
}

async function startOwn({ example, features, train, test, refresh, featuresExample, trainEvent, testEvent }) {
  clearInterval(own.timer);
  own.example = example || null;
  document.querySelectorAll("#own-examples .ex-card").forEach((b) => b.classList.toggle("selected", b.dataset.own === example));
  const fd = new FormData();
  fd.append("mode", own.mode);
  if (example) fd.append("example", example);
  if (refresh) fd.append("refresh", "true");
  if (features) fd.append("features", features);
  if (train) fd.append("train", train);
  if (test) fd.append("test", test);
  if (featuresExample) fd.append("features_example", featuresExample);
  if (trainEvent) fd.append("train_event", trainEvent);
  if (testEvent) fd.append("test_event", testEvent);
  $("own-run").disabled = true;
  $("own-body").classList.add("hidden");   // the previous result goes away while the new one is computed
  setMsg("own-msg", features ? _t("Uploading the files to the local server…") : "");
  ownProgress(0, _t(OWN_STAGES.queued));
  let start;
  try { start = await api("/api/own/run", { method: "POST", body: fd }); } catch (e) {
    $("own-progress").classList.add("hidden");
    $("own-run").disabled = false;
    setMsg("own-msg", _tx(e.message), true);
    return;
  }
  own.timer = pollJob(start.job, {
    progress: (j) => ownProgress(j.pct, ownStage(j)),
    end: () => { $("own-run").disabled = false; $("own-progress").classList.add("hidden"); },
    error: (text) => setMsg("own-msg", text, true),
    done: (r) => renderOwn(r),
  });
}

// poll a background job (/api/own/job/<id>) until it is done; a busy server may miss a few polls
function pollJob(id, { progress, end, error, done }) {
  let fails = 0, timer = null;
  const poll = async () => {
    let j;
    try { j = await api(`/api/own/job/${id}`); fails = 0; } catch (e) {
      if (++fails < 40 && !/unknown job/.test(e.message)) return;   // about 30 s without an answer
      clearInterval(timer); end(); error(_tx(e.message)); return;
    }
    progress(j);
    if (j.state === "done" || j.state === "error") {
      clearInterval(timer);
      end();
      if (j.state === "error") error(ownText(j.error_code, j.error_params, j.error)); else done(j.result);
    }
  };
  timer = setInterval(poll, 800);
  poll();
  return timer;
}

function ownStage(j) {
  let s = OWN_STAGES[j.stage] ? _t(OWN_STAGES[j.stage]) : "";
  const m = /^cnn seed (\d)$/.exec(j.stage || "");
  if (m) s = _t("Training CNN seed {k} of 3 (U-Net ResNet-18, 30 epochs)…", { k: +m[1] + 1 });
  if (j.state === "running" && j.elapsed_s != null) s += ` · ${_t("{s} s", { s: Math.round(j.elapsed_s) })}`;
  return s;
}

function ownProgress(pct, text) {
  $("own-progress").classList.remove("hidden");
  $("own-bar").style.width = `${Math.max(2, Math.min(100, pct || 0))}%`;
  $("own-stage").textContent = text || "";
}

function renderOwn(r) {
  const ex = OWN_EXAMPLES.find((x) => x.name === own.example);
  const hist = r.model?.kind === "history";
  const label = hist ? _t("History model (trained here on the earlier flood)") : _t("Combined model, 8 areas");
  $("own-body").classList.remove("hidden");
  $("own-title").textContent = ex ? `${_t(ex.area)} · ${_t(ex.date)}` : _t("Your area");
  $("own-badge").textContent = label;
  const sc = r.scores?.ensemble;
  $("own-big").textContent = sc ? pct(sc.capture20) : "–";
  if (sc) $("own-say").innerHTML = _t("of the flood fell in the <b>watch zone</b>, the 20% of the area rated most at risk by the model. A random pick: 20%.");
  else $("own-say").textContent = _t("No test flood map, so there is no score: the map shows the watch zone (white line), the 20% of land rated most at risk.");
  $("own-im-risk").src = r.images.risk_ensemble;
  $("own-cap-risk").textContent = `${potentialLabel("ensemble", 0.5)} · ${label}`;
  const showImg = (fig, img, src) => { $(fig).classList.toggle("hidden", !src); if (src) $(img).src = src; };
  showImg("own-fig-test", "own-im-test", r.images.change_test);
  showImg("own-fig-train", "own-im-train", r.images.change_train);
  const rows = [];
  if (r.scores) POTENTIAL_KINDS.forEach((k) => rows.push({ model: `${potentialLabel(k, 0.5)} · ${label}`, main: k === "ensemble", ...r.scores[k] }));
  if (r.compare?.scores) POTENTIAL_KINDS.forEach((k) => rows.push({ model: `${potentialLabel(k, 0.5)} · ${_t("Combined model, 8 areas")} (${_t("comparison")})`, ...r.compare.scores[k] }));
  $("own-scores").replaceChildren(...(rows.length ? [table([
    { label: "Model", render: (x) => { const s = el("span", {}, x.model); if (x.main) s.style.fontWeight = "650"; return s; } },
    { label: "AUC", num: true, render: (x) => fmt(x.auc) },
    { label: "AP", num: true, render: (x) => fmt(x.ap) },
    { label: "In the watch zone (random: 20%)", num: true, render: (x) => pct(x.capture20, 1) },
  ], rows)] : []));
  const notes = (r.notes || []).map((n) => (typeof n === "string" ? _tx(n) : ownText(n.code, n.params, n.text)));
  if (ex?.name === "demak_history" && r.compare) notes.push(_t("The combined model of 8 areas was trained with Demak, so its score here is not a test on an unseen area."));
  $("own-notes").replaceChildren(...notes.map((t) => el("li", {}, t)));
  $("own-notes").classList.toggle("hidden", !notes.length);
  const lc = r.label_counts || {};
  const parts = [];
  if (hist) {
    const ts = r.model.train_seconds || {};
    parts.push(_t("History model: logistic regression + CNN seeds {seeds}, {ep} epochs, Ensemble 50/50; trained on {n} flooded 30 m cells of the earlier flood.", {
      seeds: (r.model.cnn_seeds || []).join(", "), ep: r.model.epochs, n: num(lc.train?.flooded) }));
    if (r.model.seeds_cut) parts.push(_t("Only 1 CNN seed: 3 seeds would take more than 3 minutes on this computer."));
    if (ts.cnn) parts.push(_t("Training time: logistic regression {a} s, CNN {b} s.", { a: fmt(ts.logreg, 0), b: (ts.cnn || []).map((x) => fmt(x, 0)).join(" + ") }));
  } else {
    parts.push(_t("Combined model of 8 areas (Demak, Cirebon, Karawang, Pekalongan, Subang, Pati, Grobogan, Serang), used as it is, without retraining."));
  }
  if (lc.test) parts.push(_t("Test flood map: {n} flooded 30 m cells.", { n: num(lc.test.flooded) }));
  if (ex?.reported != null && sc) parts.unshift(_t("Reported before for this example: Ensemble AUC {a}; this run: {b}.", { a: fmt(ex.reported), b: fmt(sc.auc) }));
  $("own-model-note").textContent = parts.join(" ");
  const t = r.timings_s || {};
  const tv = { a: fmt(t.validate, 1), b: fmt(t.train, 1), c: fmt(t.predict, 1), d: fmt(t.score, 1), e: fmt(t.total, 1), dev: r.device || "" };
  $("own-times").textContent = r.cached ? _t("Saved result (computed earlier on this computer).") : hist
    ? _t("Time: checking {a} s · training {b} s · map {c} s · scoring {d} s · total {e} s ({dev}).", tv)
    : _t("Time: checking {a} s · map {c} s · scoring {d} s · total {e} s ({dev}).", tv);
  if (r.cached && own.example) {
    const b = el("button", { class: "small", type: "button" }, _t("Run again (no cache)"));
    b.onclick = () => startOwn({ example: own.example, refresh: true });
    $("own-times").appendChild(document.createTextNode(" "));
    $("own-times").appendChild(b);
  }
  setMsg("own-msg", "");
}

// ------------------------------------------------------------------ flood events (/api/events, src/events.py)
const eventsState = { list: [], view: null, wa: {} };
const PAIR_STAGES = { queued: "Waiting…", waiting: "Waiting for the GPU (another job is running)…", validate: "Checking the files…",
  water_before: "Mapping water before the flood (E1, 3 seeds)…", water_during: "Mapping water during the flood (E1, 3 seeds)…",
  change: "Making the change map…" };

const pw = { cur: null, view: "new", receded: false, head: null };

// a copy of the "Real floods" card for the radar-pair results (ids wa-* -> pw-*); the technical details stay behind
function makePairCard() {
  const card = $("wa-result").cloneNode(true);
  card.id = "pw-result";
  card.querySelector("#cs-details")?.remove();
  card.querySelector("#wa-go")?.remove();
  card.querySelectorAll("[id]").forEach((e) => { if (e.id.startsWith("wa-")) e.id = `pw-${e.id.slice(3)}`; });
  $("pair-wa").replaceChildren(card);
  bindCompare("pw-view", "pw-slider");
  document.querySelectorAll("#pw-tabs button").forEach((b) => { b.onclick = () => { pw.view = b.dataset.v; renderWaCard("pw", pw, pw.head); }; });
  $("pw-rec").onchange = () => { pw.receded = $("pw-rec").checked; renderWaCard("pw", pw, pw.head); };
}

async function setupPair() {
  document.querySelectorAll("#up-modes button").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#up-modes button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      $("up-single").classList.toggle("hidden", b.dataset.mode !== "single");
      $("up-pair").classList.toggle("hidden", b.dataset.mode !== "pair");
    };
  });
  makePairCard();
  $("pair-run").onclick = startPair;
  $("pair-save").onclick = savePair;
  // ready-made: the three "Real floods" cards (assets/whole_area.json), shown at once
  const list = await fetch("assets/whole_area.json").then((r) => (r.ok ? r.json() : [])).catch(() => []);
  eventsState.wa = Object.fromEntries(list.map((v) => [v.sample, v]));
  $("pair-pills").replaceChildren(...UP_EXAMPLES.filter((x) => eventsState.wa[x.file]).map((x) => {
    const b = el("button", { type: "button", role: "tab", "data-file": x.file, "aria-selected": "false" }, _t(x.pill));
    b.onclick = () => showReady(x.file);
    return b;
  }));
  loadEvents();
}

// a "Real floods" card shown as it is (no processing)
function showReady(file, title) {
  const v = eventsState.wa[file], x = UP_EXAMPLES.find((e) => e.file === file) || {};
  if (!v) return;
  const before = evDayLong(v.before_date), date = _t(x.date);
  renderPair({ title: title || null, view: v, before_date: v.before_date, during_date: v.date }, {
    ready: true, head: { area: title ? _tx(title) : _t(x.area),
      titles: { before: `${_t(x.short)} · ${before}`, during: `${_t(x.short)} · ${date}`, new: `${_t(x.short)} · ${before} → ${date}` } } });
  document.querySelectorAll("#pair-pills button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.file === file)));
}

function startPair() {
  const title = $("pair-title").value.trim(), bd = $("pair-before-date").value, dd = $("pair-during-date").value;
  const b = $("pair-before").files[0], d = $("pair-during").files[0];
  if (!title) { setMsg("pair-msg", ownText("title_missing"), true); return; }
  if (!bd || !dd) { setMsg("pair-msg", ownText("date_missing", { which: !bd ? "before" : "during" }), true); return; }
  if (bd >= dd) { setMsg("pair-msg", ownText("date_order"), true); return; }
  if (!b || !d) { setMsg("pair-msg", _t("Choose both radar scenes (before and during the flood)."), true); return; }
  const fd = new FormData();
  fd.append("title", title); fd.append("before_date", bd); fd.append("during_date", dd);
  fd.append("before", b); fd.append("during", d);
  $("pair-run").disabled = true;
  $("pair-body").classList.add("hidden");
  setMsg("pair-msg", _t("Uploading the files to the local server…"));
  pairProgress(0, _t(PAIR_STAGES.queued));
  api("/api/pair/run", { method: "POST", body: fd }).then((start) => {
    setMsg("pair-msg", "");
    pollJob(start.job, {
      progress: (j) => pairProgress(j.pct, (PAIR_STAGES[j.stage] ? _t(PAIR_STAGES[j.stage]) : "") +
        (j.state === "running" && j.elapsed_s != null ? ` · ${_t("{s} s", { s: Math.round(j.elapsed_s) })}` : "")),
      end: () => { $("pair-run").disabled = false; $("pair-progress").classList.add("hidden"); },
      error: (text) => setMsg("pair-msg", text, true),
      done: (r) => renderPair(r, { pending: r.pending }),
    });
  }).catch((e) => { $("pair-run").disabled = false; $("pair-progress").classList.add("hidden"); setMsg("pair-msg", _tx(e.message), true); });
}

function pairProgress(pct, text) {
  $("pair-progress").classList.remove("hidden");
  $("pair-bar").style.width = `${Math.max(2, Math.min(100, pct || 0))}%`;
  $("pair-stage").textContent = text || "";
}

function renderPair(r, { pending, builtin, saved, ready, head } = {}) {
  $("pair-body").classList.remove("hidden");
  const title = r.title ? _tx(r.title) : "";
  const b = r.before_date ? evDayLong(r.before_date) : "", d = r.during_date ? evDayLong(r.during_date) : "";
  pw.cur = r.view;
  pw.view = "new";
  pw.receded = false;
  pw.head = head || { area: title, titles: { before: b, during: d, new: `${b} → ${d}` } };
  renderWaCard("pw", pw, pw.head);
  const notes = (r.notes || []).map((n) => (typeof n === "string" ? _tx(n) : ownText(n.code, n.params, n.text)));
  if (ready) notes.unshift(_t("Result computed already; upload your own files to run the model."));
  if (!r.view?.images?.radar) notes.push(_t("No radar picture is kept for this event, so the slider shows the map only."));
  $("pair-notes").replaceChildren(...notes.map((t) => el("li", {}, t)));
  $("pair-notes").classList.toggle("hidden", !notes.length);
  const a = r.areas || {};
  const parts = [ready ? _t("Built-in event") : builtin ? _t("Built-in event") : saved ? _t("Saved event") : _t("New result (not saved yet)")];
  if (r.permanent_water) parts.push(_t("Permanent water: {src}.", { src: r.permanent_water }));
  if (r.hand_filter && a.removed_by_hand_km2 != null) parts.push(_t("HAND filter (> 15 m) removed {km} of new water.", { km: km2(a.removed_by_hand_km2 || 0, 2) }));
  const t = r.timings_s;
  if (t) parts.push(_t("Time: checking {a} s · water before {b} s · water during {c} s · change map {d} s · total {e} s ({dev}).", {
    a: fmt(t.validate, 1), b: fmt(t.water_before, 1), c: fmt(t.water_during, 1), d: fmt(t.change, 1), e: fmt(t.total, 1), dev: r.device || "" }));
  parts[0] = `${parts[0]}.`;
  $("pair-meta").textContent = parts.join(" ");
  $("pair-save").classList.toggle("hidden", !pending);
  $("pair-save").disabled = false;
  $("pair-save").dataset.pending = pending || "";
  setMsg("pair-saved", "");
  if (!ready) document.querySelectorAll("#pair-pills button").forEach((x) => x.setAttribute("aria-selected", "false"));
  eventsState.view = r;
}

async function savePair() {
  const r = eventsState.view;
  if (!r || !$("pair-save").dataset.pending) return;
  $("pair-save").disabled = true;
  try {
    const e = await api("/api/events/save", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pending: $("pair-save").dataset.pending, title: r.title, before_date: r.before_date, during_date: r.during_date }) });
    $("pair-save").classList.add("hidden");
    setMsg("pair-saved", _t("Saved to the event list: you can now pick it in Flood-prone areas."));
    await loadEvents(e.id);
  } catch (err) { $("pair-save").disabled = false; setMsg("pair-saved", _tx(err.message), true); }
}

async function viewEvent(id) {
  try {
    const r = await api(`/api/events/${encodeURIComponent(id)}/view`);
    document.querySelector('#up-modes [data-mode="pair"]').click();
    if (r.wa_sample && eventsState.wa?.[r.wa_sample]) showReady(r.wa_sample, r.title);
    else renderPair(r, { builtin: r.builtin, saved: !r.builtin });
    $("pair-body").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) { setMsg("events-msg", _tx(e.message), true); }
}

async function loadEvents(highlight) {
  try { eventsState.list = await api("/api/events"); } catch { eventsState.list = []; setMsg("events-msg", _t("model server offline: start python -m app.server to test your own area"), true); }
  const rows = eventsState.list;
  $("events-list").replaceChildren(rows.length ? table([
    { label: "Event", render: (e) => { const s = el("span", {}, _tx(e.title)); if (e.id === highlight) s.style.fontWeight = "650"; return s; } },
    { label: "Dates", render: (e) => `${e.before_date} → ${e.during_date}` },
    { label: "New flood water", num: true, render: (e) => km2(e.areas?.new_km2, 1) },
    { label: "", render: (e) => {
      const box = el("span", { class: "ev-actions" });
      const v = el("button", { class: "small", type: "button" }, _t("View map"));
      v.onclick = () => viewEvent(e.id);
      box.appendChild(v);
      if (!e.builtin) {
        const d = el("button", { class: "small danger", type: "button" }, _t("Delete"));
        d.onclick = async () => {
          if (!confirm(_t("Delete the event \"{t}\"? This can't be undone.", { t: e.title }))) return;
          try { await api(`/api/events/${encodeURIComponent(e.id)}`, { method: "DELETE" }); await loadEvents(); } catch (err) { setMsg("events-msg", _tx(err.message), true); }
        };
        box.appendChild(d);
      } else box.appendChild(el("span", { class: "note" }, _t("built-in")));
      return box;
    } },
  ], rows) : el("p", { class: "note" }, _t("No events yet.")));
  if ($("own-train-src")) fillEventPickers();
}

// ------------------------------------------------------------------ boot
async function boot() {
  await loadI18n();
  setupPages();
  setupTermPopover();
  fillHomeRisk();
  const getJSON = (p) => fetch(p).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const [results, chips, events] = await Promise.all([getJSON("assets/results.json"), getJSON("assets/chips.json"), getJSON("assets/events.json")]);
  state.results = results; state.chips = chips || [];
  const list = events || [];
  await Promise.all(list.map(async (e) => { state.events[e.event] = await getJSON(`assets/${e.event}.json`); }));
  state.demak = state.events.demak_2024 || null;
  await loadStatus();
  fillTiles();
  if (results) renderResults();
  if (list.length) { await setupEvents(list); renderRisk(); renderNewVsRepeat(); }
  if (!results || !list.length) document.body.insertBefore(el("p", { class: "msg err", style: "padding:12px 28px" },
    _t("Site data missing: run  python -m app.build_assets  and reload.")), document.body.firstChild.nextSibling);

  const countries = [...new Set(state.chips.map((c) => c.country))].sort();
  countries.forEach((c) => $("f-country").appendChild(el("option", { value: c }, c)));
  ["f-country", "f-s2", "f-sort"].forEach((id) => $(id).addEventListener("change", renderChipList));
  renderChipList();
  setupTryExamples();
  setupSources();
  if (state.chips.length) {
    const first = state.chips.find((c) => c.id === TRY_EXAMPLES[0].chip) ||
      [...state.chips].filter((c) => c.has_s2).sort((a, b) => b.water_frac - a.water_frac)[0] || state.chips[0];
    selectChip(first).then(() => { if (state.status && first.id === TRY_EXAMPLES[0].chip) { $("exp-select").value = "e1_unet_s1"; onRun(); } });
  }
  $("run-btn").onclick = onRun;
  $("all-btn").onclick = onCompareAll;
  setupUpload();
  setupRegions();
  setupPair();
  setupOwn();
  renderMoreData();
  applyTerms();
}
boot();
