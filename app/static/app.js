/* Flood-mapping presentation site. Vanilla JS, no external requests.
 * Data: assets/*.json (python -m app.build_assets) and the live /api routes (app/server.py).
 * Text from data files is always inserted with textContent, never innerHTML. */
"use strict";

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const pct = (x, d = 0) => (x == null ? "–" : `${(100 * x).toFixed(d)}%`);
const km2 = (x, d = 1) => (x == null ? "–" : `${Number(x).toLocaleString("en-GB", { maximumFractionDigits: d, minimumFractionDigits: d })} km²`);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dayLabel = (iso) => { const d = new Date(iso + "T00:00:00Z"); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`; };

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
const TERMS = {
  iou: "IoU: the overlap between predicted and true water, divided by their union. 1 = perfect, 0 = no overlap.",
  auc: "AUC: how well the map ranks flooded places above dry ones. 0.5 = guessing, 1 = perfect.",
  ap: "AP (average precision): how many of the top-ranked places really flooded, averaged over the ranking. A random map scores the flooded share.",
  top20: "Top 20%: the share of the real flood inside the 20% of land the map rates most at risk. A random map gets 20%.",
  seed: "Seed: the random start of a training run. We train each CNN 3 times with different seeds and average them.",
  ensemble: "Ensemble: the average of the CNN's and the logistic regression's rankings (50/50).",
};
const TERM_HEADERS = { AUC: "auc", AP: "ap", "In top 20%": "top20", "Top 20%": "top20", "Test IoU": "iou", "Valid IoU": "iou",
  IoU: "iou", "Wave 1 AUC": "auc", "Wave 2 AUC": "auc", "Wave 2 AP": "ap" };
function termSpan(text, key) { const sp = el("span", { class: "term", tabindex: "0", title: TERMS[key] }, text); return sp; }
function applyTerms(root = document) {
  root.querySelectorAll(".term[data-term]").forEach((e) => { e.title = TERMS[e.dataset.term] || ""; e.tabIndex = 0; });
}
function table(columns, rows, opts = {}) {
  const t = el("table");
  const tr = el("tr");
  columns.forEach((c) => {
    const th = el("th", c.num ? { class: "num" } : {});
    if (TERM_HEADERS[c.label]) th.appendChild(termSpan(c.label, TERM_HEADERS[c.label])); else th.textContent = c.label;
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
    s.textContent = `${state.status.gpu ? state.status.gpu.replace("NVIDIA GeForce ", "") : "CPU"} · ${n} models ready`;
    s.className = "status ok";
  } catch {
    s.textContent = "model server offline: showcase only";
    s.className = "status bad";
  }
}

// ------------------------------------------------------------------ hero tiles
function fillTiles() {
  const byId = Object.fromEntries((state.results?.experiments || []).map((e) => [e.id, e]));
  if (byId.e2_unet_s2) $("t-s2").textContent = fmt(byId.e2_unet_s2.test_iou, 2);
  if (byId.e1_unet_s1) { $("t-s1").textContent = fmt(byId.e1_unet_s1.test_iou, 2); $("r-e1").textContent = fmt(byId.e1_unet_s1.test_iou); }
  const base = state.results?.baselines || [];
  if (base.length) $("r-base").textContent = fmt(Math.max(...base.map((b) => b.test_iou)));
  const w1 = state.demak?.changes.find((c) => c.wave === "wave1");
  if (w1) $("t-demak").textContent = `${Math.round(w1.areas_km2["new flood water"])} km²`;
  if (state.demak) {
    const nOpt = new Set(state.demak.optical.map((o) => o.phase));
    const missing = state.demak.phases.filter((p) => !nOpt.has(p)).length;
    $("t-cloud").textContent = `${missing} of ${state.demak.phases.length}`;
  }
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
  box.replaceChildren(...list.map((c) => {
    const b = el("button", { class: "chip", role: "option", "aria-selected": String(state.chip?.id === c.id), title: c.id });
    const img = el("img", { alt: `${c.id} thumbnail`, loading: "lazy" });
    img.src = `/api/chips/${encodeURIComponent(c.id)}/thumb.png`;
    img.onerror = () => { img.style.visibility = "hidden"; };
    b.appendChild(img);
    b.appendChild(el("span", {}, `${c.country} · ${pct(c.water_frac)} water`));
    b.onclick = () => selectChip(c);
    return b;
  }));
}

async function selectChip(c) {
  state.chip = c;
  renderChipList();
  $("chip-title").textContent = c.id;
  const iouE1 = c.iou.e1_unet_s1, iouE2 = c.iou.e2_unet_s2;
  $("chip-meta").textContent = `${c.country} · ${pct(c.water_frac, 1)} water in the label · ` +
    `${c.has_s2 ? "optical available" : "radar only"} · recorded test IoU: E1 ${fmt(iouE1, 2)}, E2 ${fmt(iouE2, 2)}`;
  $("pred").classList.add("hidden");
  $("compare").classList.add("hidden");
  ["im-vh", "im-rgb", "im-label"].forEach((id) => $(id).removeAttribute("src"));
  fillExpSelect();
  setMsg("try-msg", "Loading chip…");
  try {
    const d = await api(`/api/chips/${encodeURIComponent(c.id)}`);
    $("im-vh").src = d.vh; $("im-label").src = d.label;
    $("im-rgb").parentElement.classList.toggle("empty", !d.rgb);
    if (d.rgb) $("im-rgb").src = d.rgb;
    setMsg("try-msg", "");
    $("run-btn").disabled = $("all-btn").disabled = false;
  } catch (e) {
    setMsg("try-msg", `Couldn't load the chip (${e.message}). Is the server running? python -m app.server`, true);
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
    const o = el("option", { value: e.id }, `${e.label}${ok.has(e.id) ? "" : " (needs optical)"}`);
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
  setMsg("try-msg", loaded ? "Running…" : "Loading the three seed models, then running (first time only)…");
  try {
    const r = await runChip(exp);
    state.status?.loaded?.push(exp);
    $("im-overlay").src = r.images.overlay; $("im-prob").src = r.images.prob; $("im-err").src = r.images.errors;
    $("pred").classList.remove("hidden");
    const s = r.scores;
    scoreList($("scores"), [
      ["IoU (water)", fmt(s.iou)], ["Precision", fmt(s.precision)], ["Recall", fmt(s.recall)],
      ["Predicted water", km2(r.water_km2, 2)], ["Labelled water", km2(r.label_water_km2, 2)],
      ["Inference", `${Math.round(r.runtime_ms)} ms`],
    ]);
    const label = (state.results.experiments.find((e) => e.id === exp) || {}).label || exp;
    setMsg("try-msg", `${label}: ensemble of ${r.n_models} seeds on ${r.device.toUpperCase()}. ` +
      (s.iou == null ? "This chip has no labelled water, so IoU is undefined: look at the false alarms instead." : ""));
  } catch (e) {
    setMsg("try-msg", e.message, true);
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
    setMsg("try-msg", `Running ${e.label} (${i + 1} of ${exps.length})…`);
    try {
      const r = await runChip(e.id);
      rows.push({ label: e.label, iou: r.scores.iou, p: r.scores.precision, rc: r.scores.recall, km: r.water_km2, ms: r.runtime_ms });
    } catch (err) {
      rows.push({ label: e.label, error: err.message });
    }
  }
  const best = Math.max(...rows.map((r) => r.iou ?? -1));
  box.replaceChildren(el("h3", {}, `All models on ${state.chip.id}`), table([
    { label: "Model", key: "label" },
    { label: "IoU", num: true, render: (r) => r.error || fmt(r.iou) },
    { label: "", cls: "bar-cell", render: (r) => { const d = el("div", { class: "mini-bar" }); d.style.width = `${100 * (r.iou || 0)}%`; return d; } },
    { label: "Precision", num: true, render: (r) => fmt(r.p) },
    { label: "Recall", num: true, render: (r) => fmt(r.rc) },
    { label: "Water", num: true, render: (r) => km2(r.km, 2) },
    { label: "Time", num: true, render: (r) => (r.ms ? `${Math.round(r.ms)} ms` : "") },
  ], rows, { rowClass: (r) => (r.iou === best && best >= 0 ? "best" : "") }));
  setMsg("try-msg", "Models that need optical are left out when the chip has no Sentinel-2 image.");
  $("run-btn").disabled = $("all-btn").disabled = false;
}

// ------------------------------------------------------------------ upload
function bindCompare(viewId, sliderId) {
  const v = $(viewId), s = $(sliderId);
  const upd = () => v.style.setProperty("--pos", `${s.value}%`);
  s.addEventListener("input", upd); upd();
}

async function predictFile(file) {
  setMsg("up-msg", `Predicting on ${file.name} (${(file.size / 1e6).toFixed(1)} MB)…`);
  $("up-dl").classList.add("hidden");
  const fd = new FormData();
  fd.append("file", file); fd.append("exp", "auto");
  try {
    const r = await api("/api/predict/upload", { method: "POST", body: fd });
    $("up-a").src = r.images.backdrop; $("up-b").src = r.images.overlay;
    $("up-view").classList.remove("hidden");
    scoreList($("up-scores"), [
      ["Water area", km2(r.water_km2)], ["Share of valid area", pct(r.water_frac, 1)],
      ["Scene", `${r.shape[1]} × ${r.shape[0]} px`], ["NoData", pct(r.nodata_frac, 1)],
      ["Model", r.exp.startsWith("e1") ? "E1 radar" : "E2 optical"], ["Inference", `${(r.runtime_ms / 1000).toFixed(2)} s`],
    ]);
    $("up-dl").href = r.download; $("up-dl").classList.remove("hidden");
    setMsg("up-msg", `${r.kind.toUpperCase()} scene, ${r.n_models}-seed ensemble on ${r.device.toUpperCase()}` +
      (r.crs ? `, ${r.crs}.` : ". No CRS, so no km²."));
  } catch (e) {
    setMsg("up-msg", e.message, true);
  }
}

function setupUpload() {
  const drop = $("drop"), input = $("file");
  input.addEventListener("change", () => input.files[0] && predictFile(input.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && predictFile(e.dataTransfer.files[0]));
  $("sample-btn").onclick = async () => {
    try {
      const list = await api("/api/samples");
      if (!list.length) throw new Error("no sample built; run python -m app.build_assets");
      const blob = await (await fetch(`/api/samples/${encodeURIComponent(list[0].name)}`)).blob();
      predictFile(new File([blob], list[0].name, { type: "image/tiff" }));
    } catch (e) { setMsg("up-msg", e.message, true); }
  };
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
  const rows = [...exps.map((e) => ({ ...e, kind: "dl" })), ...base.map((b) => ({ ...b, kind: "base" }))];
  const W = 900, L = 210, R = 70, rowH = 34, top = 8, H = top + rows.length * rowH + 28;
  const x = (v) => L + v * (W - L - R);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
  for (let t = 0; t <= 1.0001; t += 0.2) {
    s.appendChild(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: top, y2: H - 22 }));
    s.appendChild(svg("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, t.toFixed(1)));
  }
  const card = $("bar-chart").parentElement;
  let tipEl = card.querySelector(".tooltip");
  if (!tipEl) { tipEl = el("div", { class: "tooltip hidden" }); card.appendChild(tipEl); }
  rows.forEach((r, i) => {
    const y = top + i * rowH, h = 18, cy = y + rowH / 2;
    const color = r.kind === "dl" ? "var(--series-1)" : "var(--baseline)";
    s.appendChild(svg("text", { x: L - 10, y: cy + 4, "text-anchor": "end" }, r.label));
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
      const out = [tipRow(fmt(r.test_iou), "test IoU" + (r.test_iou_std ? ` ± ${fmt(r.test_iou_std)}` : ""), color), el("div", { class: "tk" }, r.label)];
      if (r.test_seeds) out.push(el("div", { class: "tk" }, "seeds: " + r.test_seeds.map((sd) => fmt(sd.iou)).join(", ")));
      if (r.valid_iou) out.push(el("div", { class: "tk" }, `valid IoU ${fmt(r.valid_iou)}`));
      tip(tipEl, card, ev.clientX - b.left, ev.clientY - b.top, out);
    });
    hit.addEventListener("pointerleave", () => tipEl.classList.add("hidden"));
    s.appendChild(hit);
  });
  $("bar-chart").replaceChildren(s);
  $("results-table").replaceChildren(table([
    { label: "Experiment", key: "label" },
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
  markers.forEach((b) => wf.s.appendChild(svg("text", { x: x(b.date) + 5, y: 26, style: "fill:var(--accent);font-weight:600" }, `${b.label} · ${dayLabel(b.date)}`)));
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
    rf.s.appendChild(svg("text", { x: x(iso), y: 150 - 6, "text-anchor": "middle" }, `1 ${MONTHS[m.getUTCMonth()]}`));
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
        tipRow(rainBy[iso] == null ? "–" : `${fmt(rainBy[iso], 1)} mm`, "rain", "var(--baseline)")];
      const gap = Math.round((t(iso) - t(near.date)) / day);
      rows.push(tipRow(`${Math.round(near.water_outside_permanent_km2)} km²`,
        gap === 0 ? `water · ${near.label}` : `water at nearest pass (${dayLabel(near.date)})`, "var(--series-1)"));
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
    { label: "Phase", key: "label" },
    { label: "Water outside permanent (km²)", num: true, render: (r) => fmt(r.water_outside_permanent_km2, 1) },
    { label: `New vs ${baseRow ? dayLabel(baseRow.date) : "baseline"} (km²)`, num: true, render: (r) => fmt(r.new_vs_before_km2, 1) },
    { label: "Rain, previous 7 days (mm)", num: true, render: (r) => fmt(r.rain_7d_mm, 0) },
  ], d.water_table));
}

const LEGENDS = {
  water: [["var(--water)", "water (radar model)"], ["var(--perm)", "permanent water (JRC)"], ["var(--dry)", "dry"], ["var(--nodata)", "no data"]],
  change: [["var(--new)", "new flood water"], ["var(--perm)", "permanent / already water"], ["var(--receded)", "water receded"], ["var(--dry)", "dry"], ["var(--nodata)", "no data"]],
  sar: [["#111", "dark: smooth surface (water)"], ["#ddd", "bright: rough land, buildings"]],
  optical: [["#6b8f5a", "true colour (Sentinel-2)"], ["#fff", "white: cloud"]],
  susceptibility: [["#74290c", "most at risk (top 10% of land)"], ["#ec6c35", "middle"], ["#fbd9c4", "least at risk"],
    ["var(--nodata)", "no data"]],
};
const view = { s: 1, tx: 0, ty: 0 };
const mapState = { byId: {} };
const changeName = (c) => (c.wave.startsWith("wave") ? `Wave ${c.wave.slice(4)}` : c.wave[0].toUpperCase() + c.wave.slice(1));

// events that span two seasons show the year with their dates
const evDay = (d, iso) => (d.show_year && iso ? `${dayLabel(iso)} ${yearOf(iso)}` : dayLabel(iso));

function layerOptions(d) {
  const dates = Object.fromEntries(d.water_table.map((r) => [r.phase, r.date]));

  const optDate = Object.fromEntries(d.optical.map((o) => [o.phase, o.acq_time.slice(0, 10)]));
  const opts = d.layers.map((l) => {
    const when = l.kind === "optical" ? optDate[l.phase] : dates[l.phase];
    const kind = { water: "Water", sar: "Radar", optical: "Optical" }[l.kind];
    return { id: l.id, kind: l.kind, file: l.file, text: `${kind} · ${when ? evDay(d, when) : "?"} (${d.phase_labels[l.phase]})` };
  });
  (d.susceptibility?.layers || []).forEach((l) => opts.push({ id: l.id, kind: "susceptibility", file: l.file,
    text: `${l.text} (trained on wave 1)` }));
  (d.transfer?.layers || []).forEach((l) => opts.push({ id: l.id, kind: "susceptibility", file: l.file, text: l.text }));
  d.changes.forEach((c) => opts.push({ id: c.id, kind: "change", file: c.file,
    text: `Change · ${c.wave.startsWith("wave") ? changeName(c).toLowerCase() : changeName(c)} (${evDay(d, dates[c.from])} → ${evDay(d, dates[c.to])})` }));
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
  if (d.map_presets) d.map_presets.forEach(([label, a, b]) => presets.push([label, a, b]));
  else d.changes.forEach((c) => presets.push([`${changeName(c)}: before vs during`, `water_${c.from}`, `water_${c.to}`]));
  $("presets-note").textContent = d.map_presets_note || "";
  $("presets-note").classList.toggle("hidden", !d.map_presets_note);
  const opt = d.layers.find((l) => l.kind === "optical" && has(`sar_${l.phase}`));
  if (opt) presets.push(["Radar vs optical", `sar_${opt.phase}`, opt.id]);
  const lastTo = d.changes.length ? d.changes[d.changes.length - 1].to : null;
  // show the risk map of whichever model scored best (all features)
  const res = d.transfer ? d.transfer.results.all : d.susceptibility?.results.all;
  const score = (k) => (d.transfer ? Object.values(res?.[k] || {})[0]?.auc?.mean : res?.[k]?.wave2_heldout_auc?.mean) ?? -1;
  const riskKind = score("logreg") > score("cnn") ? "logreg" : "cnn";
  const riskId = has(`susceptibility_${riskKind}`) ? `susceptibility_${riskKind}` : "susceptibility_cnn";
  if (has(riskId) && lastTo) presets.push([d.transfer ? "Predicted risk vs actual flood" : `Risk map vs ${changeName(d.changes[d.changes.length - 1]).toLowerCase()}`, riskId, `water_${lastTo}`]);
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
      $("map-coords").textContent = `${Math.abs(lat).toFixed(4)}° ${lat < 0 ? "S" : "N"}, ${lon.toFixed(4)}° E`;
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
    const p = el("p"); p.appendChild(el("b", {}, `${km2(a["new flood water"])} of new flood water`));
    p.appendChild(document.createTextNode(`; ${km2(a["permanent / already water"], 0)} permanent or already water; ${km2(a["water receded"])} receded.`));
    box.appendChild(p);
    if (c.note) box.appendChild(el("p", { class: "note" }, c.note));
    return box;
  });
  // agreement card: the event's note, or a summary of the land-only rows
  const land = d.agreement.filter((r) => r.scope === "land only" && r.reference.startsWith("S2"));
  const agreeText = d.notes?.agreement || (land.length
    ? `On land only (permanent water removed), the radar and optical models agree with IoU ${land.map((r) => fmt(r.iou, 2)).join(", ")}. ` +
      `Water covers ${land.map((r) => `${pct(r.radar_water_frac, 1)} (radar) vs ${pct(r.ref_water_frac, 1)} (optical)`).join("; ")} of the clear land.`
    : "No optical scene under the cloud limit overlaps a radar pass, so there is no optical check for this event.");
  const ac = el("article", { class: "card" });
  ac.appendChild(el("h3", {}, "Do radar and optical agree?"));
  ac.appendChild(el("p", {}, agreeText));
  $("change-cards").replaceChildren(...cards, ...(d.hide_optical ? [] : [ac]));

  const scoped = d.agreement.some((r) => r.scope === "land only") ? d.agreement.filter((r) => r.scope === "land only") : d.agreement;
  const ag = scoped.filter((r) => r.reference.startsWith("S2"));
  $("agree-table").replaceChildren(ag.length ? table([
    { label: "Optical", render: (r) => dayLabel(String(r["optical date"]).slice(0, 10)) },
    { label: "Radar", render: (r) => dayLabel(String(r["radar date"]).slice(0, 10)) },
    { label: "Scope", render: (r) => r.scope || "whole box" },
    { label: "IoU", num: true, render: (r) => fmt(r.iou, 2) },
    { label: "Precision", num: true, render: (r) => fmt(r.precision, 2) },
    { label: "Recall", num: true, render: (r) => fmt(r.recall, 2) },
    { label: "Clear", num: true, render: (r) => pct(r.valid_frac) },
  ], ag) : el("p", { class: "note" }, "No usable optical scene for this event."));
  $("cloud-table").replaceChildren(d.optical.length ? table([
    { label: "Optical scene", render: (r) => dayLabel(r.acq_time.slice(0, 10)) },
    { label: "Cloud over the box", num: true, render: (r) => pct(r.cloud_frac) },
    { label: "", cls: "bar-cell", render: (r) => { const b = el("div", { class: "mini-bar" }); b.style.width = `${100 * (r.cloud_frac || 0)}%`; b.style.background = "var(--baseline)"; return b; } },
  ], d.optical) : el("p", { class: "note" }, "None: every Sentinel-2 scene in the date windows was over 60% cloud."));
  const optPhases = new Set(d.optical.map((o) => o.phase));
  const noOpt = d.water_table.filter((r) => !optPhases.has(r.phase));
  const allClear = d.water_table.every((r) => (r.nodata_frac ?? 0) < 0.01);
  $("cloud-note").textContent = `Optical had no usable scene (under 60% cloud) for ${noOpt.length} of ${d.water_table.length} radar dates` +
    (noOpt.length ? ` (${noOpt.map((r) => dayLabel(r.date)).join(", ")})` : "") +
    (allClear ? `. Radar saw the whole area on all ${d.water_table.length} dates.` : ".");
}

async function selectEvent(name) {
  if (!state.events[name]) state.events[name] = await fetch(`assets/${name}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const d = state.events[name];
  if (!d) return;
  state.ev = d;
  document.querySelectorAll("#event-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.event === name)));
  $("ev-title").textContent = d.title;
  $("ev-summary").textContent = d.summary || d.description;
  $("ev-unverified").classList.toggle("hidden", d.verified);
  $("ev-hard").classList.toggle("hidden", !d.hard_case);
  $("ev-notes").replaceChildren(...(d.notes_box || []).map((n) => el("li", {}, n)));
  $("ev-notes").classList.toggle("hidden", !(d.notes_box || []).length);
  ["ev-timeline", "ev-table"].forEach((id) => $(id).classList.toggle("hidden", !!d.hide_timeline));
  $("ev-optical").classList.toggle("hidden", !!d.hide_optical);
  if (!d.hide_timeline) renderTimeline(d);
  loadMaps(d);
  renderCaseCards(d);
}

function setupEvents(list) {
  $("event-tabs").replaceChildren(...list.map((e) => {
    const b = el("button", { role: "tab", "data-event": e.event }, e.short);
    b.onclick = () => selectEvent(e.event);
    return b;
  }));
  $("event-tabs").classList.toggle("hidden", list.length < 2);
  setupMapControls();
  return selectEvent(list[0].event);
}

// ------------------------------------------------------------------ susceptibility
const MODEL_LABEL = { cnn: "CNN (U-Net)", logreg: "Logistic regression" };
const MODEL_SHORT = { cnn: "CNN", logreg: "LogReg" };
const VARIANT_LABEL = { all: "all features", terrain_only: "terrain only" };
const FEATURE_LABEL = {
  elev: "elevation", slope: "slope", hand: "height above river", log_upa: "upstream drainage area",
  dist_river_km: "distance to river", occurrence: "water history (JRC)", wc_10: "trees", wc_20: "shrubland",
  wc_30: "grassland", wc_40: "cropland", wc_50: "built-up", wc_60: "bare ground", wc_80: "open water",
  wc_90: "herbaceous wetland", wc_95: "mangrove",
};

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
  $("rk-best").textContent = tie ? "CNN ≈ LogReg" : MODEL_LABEL[best.kind];
  $("rk-best").nextElementSibling.textContent = tie ? "the models tie: the gap is within the spread across folds" : "best model (wave-2 AUC)";
  const base = rows[0].m.wave2_heldout_base_rate.mean;
  $("risk-table").replaceChildren(table([
    { label: "Model", render: (r) => (r.random ? "Random map" : `${MODEL_SHORT[r.kind]} · ${VARIANT_LABEL[r.variant]}`) },
    { label: "Wave 1 AUC", num: true, render: (r) => (r.random ? "0.500" : pm(r, "wave1_heldout_auc")) },
    { label: "Wave 2 AUC", num: true, render: (r) => (r.random ? "0.500" : pm(r, "wave2_heldout_auc")) },
    { label: "In top 20%", num: true, render: (r) => (r.random ? "20%" : pct(r.m.wave2_heldout_capture20.mean)) },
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
        fill: v >= 0 ? "var(--new)" : "var(--series-1)" }));
      g.appendChild(svg("text", { x: v >= 0 ? x0 + w + 4 : x0 - w - 4, y: y + 15, "text-anchor": v >= 0 ? "start" : "end" }, (v >= 0 ? "+" : "") + v.toFixed(2)));
    });
    $("risk-coef").replaceChildren(g);
  }
  const toMap = async (event) => {
    await selectEvent(event);
    const key = Object.keys(mapState.presets || {}).find((k) => mapState.presets[k][0].startsWith("susceptibility_"));
    if (key) showPreset(...mapState.presets[key]);
    document.querySelector(".map-tools").scrollIntoView({ behavior: "smooth" });
  };
  $("risk-map-btn").onclick = () => toMap("demak_2024");
  renderTransfer(best, toMap);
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
    $("tr-lr").nextElementSibling.textContent = "logistic regression: AUC on the new events (range, hard case excluded)";
    $("tr-cnn").nextElementSibling.textContent = "CNN: AUC on the new events (range, hard case excluded)";
  }
  $("tr-vs").textContent = fmt(demakBest.m.wave2_heldout_auc.mean, 2);
  $("transfer-table").replaceChildren(table([
    { label: "New event", render: (r) => { const sp = el("span", {}, r.ev.short); if (r.ev.hard_case) sp.appendChild(el("small", {}, " · hard case")); return sp; } },
    { label: "Model", render: (r) => MODEL_SHORT[r.kind] },
    { label: "Flooded (radar)", num: true, render: (r) => `${Math.round(r.km)} km² · ${pct(r.share)}` },
    { label: "AUC", num: true, render: (r) => { const sp = el("span", { class: "nowrap" }, fmt(r.m.auc.mean)); if (r.m.auc.std) sp.appendChild(el("small", {}, ` ± ${fmt(r.m.auc.std, 3)}`)); return sp; } },
    { label: "Top 20%", num: true, render: (r) => pct(r.m.capture20.mean) },
    { label: "AP", num: true, render: (r) => `${fmt(r.m.ap.mean, 2)}` },
    { label: "", render: (r) => { if (r.kind !== "logreg") return null; const b = el("button", { class: "small" }, "Map ↑"); b.onclick = () => toMap(r.ev.event); return b; } },
  ], rows, { rowClass: (r) => (r.ev.hard_case ? "muted" : "") }));
}

// ------------------------------------------------------------------ new places vs remembering the first flood
const nvrState = { panels: [] };

function renderNvrPanel(d, kind) {
  const first = d.first || "wave 1", second = d.second || "wave 2";
  const kinds = (d.kinds || ["cnn"]).filter((k) => d.cards[Object.keys(d.cards)[0]][k]);
  const main = kinds.includes(d.main) ? d.main : kinds[0];
  const sel = kinds.includes(kind) ? kind : main;
  nvrState.current = { d, kind: sel };
  const w = d.ensemble_cnn_weight;
  const tag = d.model_label ? `${MAIN_TAG}: ${d.model_label}` : MAIN_TAG;   // e.g. a region's history model
  const lab = (k) => `${potentialLabel(k, w)}${k === main ? ` · ${tag}` : ""}`;
  const cap = (x) => x[0].toUpperCase() + x.slice(1);
  $("nvr-title").textContent = d.title || `Did it predict new places, or just remember ${first}?`;
  $("nvr-intro").textContent = d.intro || "";
  $("nvr-notes").replaceChildren(...(d.notes || []).map((n) => el("li", {}, n)));
  $("nvr-notes").classList.toggle("hidden", !(d.notes || []).length);
  // model switch: the main model by default, the others to compare
  $("nvr-models").replaceChildren(...kinds.map((k) => {
    const b = el("button", { class: "small", "aria-pressed": String(k === sel) }, lab(k));
    b.onclick = () => renderNvrPanel(d, k);
    return b;
  }));
  $("nvr-w1").src = d.images.wave1; $("nvr-w2").src = d.images.wave2;
  $("nvr-risk").src = (d.risk_images && d.risk_images[sel]) || d.images.risk;
  $("nvr-cap-w1").textContent = `${cap(first)} flood (${dayLabel(d.wave1_date)} vs ${dayLabel(d.baseline_date)}): the training data`;
  const trained = /\(([^)]*)\)/.exec(d.model || "");
  $("nvr-cap-risk").textContent = `Flood potential · ${lab(sel)}` + (trained ? ` (${trained[1]})` : "");
  $("nvr-cap-w2").textContent = `${cap(second)} flood (${dayLabel(d.wave2_date)} vs ` +
    `${dayLabel(d.second_baseline_date || d.baseline_date)}): ${km2(d.cells.new_km2, 0)} new, ${km2(d.cells.repeat_km2, 0)} again`;
  $("nvr-lg-1").textContent = `flooded in ${first}`;
  $("nvr-lg-2").textContent = `${second}: flooded again (also in ${first})`;
  $("nvr-lg-3").textContent = `${second}: new flooding (dry in ${first})`;
  const cards = Object.values(d.cards).sort((a, b) => b.frac - a.frac).map((c) => {
    const box = el("article", { class: "card" });
    const zone = pct(c.frac);
    box.appendChild(el("h3", {}, `Top-${zone} zone · ${potentialLabel(sel, w)}`));
    const rows = [
      [`of the ${second} new flooding fell in the zone`, "new_flood_captured", `random map: ${zone}`],
      [`of the zone stayed dry in ${first} (the model's guesses for new places)`, "dry_share", ""],
      [`of those dry-in-${first} cells flooded in ${second}`, "hit_rate", `chance: ${pct(c[sel].base_rate)}`],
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
  $("nvr-sentence").textContent = `Of the areas ${potentialLabel(sel, w)}${sel === main ? ` (${tag})` : ""} rated most ` +
    `at risk (top 20%) that stayed dry in ${first}, ${pct(t20[sel].hit_rate)} flooded in ${second} ` +
    `(${pct(t20[sel].base_rate)} expected by chance). The memorizer, which simply marks where ${first} flooded, can only ` +
    `guess new places at random (${pct(t20.memorizer.hit_rate)}).`;
  $("nvr-rule").textContent = `The memorizer is the ${first} flood map used as the prediction. ${d.rule} ` +
    `Row a uses the cells scored for new flooding (cells that flooded again are left out). Model: ${d.model}; no retraining. ` +
    `${km2(d.cells.new_km2, 0)} of new flooding (${d.cells.new.toLocaleString("en-GB")} cells of 30 m).`;
  renderNvrSubsets(d, lab, main);
  [...$("nvr-tabs").children].forEach((b) => b.setAttribute("aria-selected", String(b.dataset.key === d.event)));
}

// all / repeated / new flooding: the panel's model (main first), the memorizer, and a comparison model if any
function renderNvrSubsets(d, lab, main) {
  const box = $("nvr-subsets-box");
  box.classList.toggle("hidden", !d.subsets);
  if (!d.subsets) return;
  const who = d.model_label ? ` (${d.model_label})` : "";
  const kinds = [main, ...(d.kinds || []).filter((k) => k !== main)];
  const SUB = { all: "all flooding", repeat: `flooded again (also in ${d.first})`, new: `new flooding (dry in ${d.first})` };
  const rows = [];
  for (const sub of ["all", "repeat", "new"]) {
    const t = d.subsets[sub];
    if (!t) continue;
    const n = `${SUB[sub]} · ${t.flooded_cells.toLocaleString("en-GB")} cells, ${km2(t.flooded_km2, 0)}`;
    kinds.forEach((k) => t[k] && rows.push({ sub: n, model: lab(k) + (k === main ? "" : who), ...t[k], main: k === main }));
    if (t.memorizer) rows.push({ sub: n, model: `Memorizer (${d.first} flood map)`, ...t.memorizer });
    const c = d.compare?.subsets?.[sub]?.ensemble;
    if (c) rows.push({ sub: n, model: `${d.compare.label}: ${potentialLabel("ensemble", d.ensemble_cnn_weight)}`, ...c, compare: true });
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
    const b = el("button", { role: "tab", "data-key": p.data.event }, p.tab);
    b.onclick = () => renderNvrPanel(p.data, nvrState.current?.kind);
    return b;
  }));
  tabs.classList.toggle("hidden", nvrState.panels.length < 2);
  renderNvrPanel(nvrState.panels[0].data);
}

// ------------------------------------------------------------------ test a new area
const STAGE_LABEL = {
  load_e1: "Load radar model (E1, 3 seeds)", load_susceptibility: "Load susceptibility models",
  validate: "Check the input files", resample: "Line up the landscape layers with the radar grid",
  water_flood: "Radar water, flood date (E1)", water_before: "Radar water, before the flood (E1)",
  flood_map: "New water − permanent − before, HAND filter", susceptibility: "Flood potential (CNN 3 seeds, LR, ensemble)",
  score: "Score against the radar flood", write: "Write the GeoTIFFs", render: "Draw the maps", total: "Total",
};
const regionState = { list: [] };
// labels of the three potential maps; which one is the main model comes from the data (src.susceptibility.MAIN_MAP)
const POTENTIAL_KINDS = ["ensemble", "cnn", "logreg"];
function potentialLabel(kind, weight) {
  const w = weight == null ? 0.5 : weight;
  return { ensemble: `Ensemble (CNN + LR, ${Math.round(100 * w)}/${Math.round(100 * (1 - w))})`, cnn: "CNN",
    logreg: "Logistic regression" }[kind] || kind;
}
const MAIN_TAG = "main model";

function renderRegion(r) {
  const a = r.areas_km2, m = r.region_meta || {};
  // history rule: this area's own model (trained on its earlier flood) is the main model, the general one beside it
  const hist = r.susceptibility_model?.history ? r.susceptibility_model.label : null;
  const MAIN = hist ? `${MAIN_TAG}: ${hist}` : MAIN_TAG;
  $("rg-body").classList.remove("hidden");
  $("rg-hand").textContent = r.hand_max_m;
  $("rg-meta").textContent = [m.title, m.flood_date && `flood date ${m.flood_date}`,
    m.before_date ? `before ${m.before_date}` : "no pre-flood scene", r.permanent_water_source,
    `${r.shape_10m[1]} × ${r.shape_10m[0]} px at 10 m`].filter(Boolean).join(" · ");
  $("rg-trained").textContent = m.trained_here
    ? `The susceptibility models were trained on Demak wave 1 (8 Feb breach). This run scores them on wave 2 (${m.flood_date ? dayLabel(m.flood_date) : "wave 2"}), ` +
      "a test in time but not in space, because the models have already seen this landscape."
    : (hist ? `Model: ${hist}. ${m.history_model?.rule || ""} ` : "") + (m.notes || "");
  $("rg-trained").classList.toggle("hidden", !$("rg-trained").textContent);
  $("rg-new").textContent = km2(a.new_water_hand_km2, 0);
  $("rg-new-raw").textContent = km2(a.new_water_km2, 0);
  $("rg-new-raw").nextElementSibling.textContent =
    `new flood water before the HAND filter (${km2(a.removed_by_hand_km2, 1)} dropped)`;
  const w = r.susceptibility_model?.ensemble_cnn_weight;
  const main = r.main_map && r.images[`risk_${r.main_map}`] ? r.main_map : "cnn";
  const mainLabel = `${potentialLabel(main, w)} · ${MAIN}`;
  $("rg-zone").textContent = km2(r.zone_km2[main], 0);
  $("rg-zone-lab").textContent = `high-risk zone: the 20% of land rated most at risk by ${potentialLabel(main, w)} (${MAIN})`;
  $("rg-capture").textContent = r.scores ? pct(r.scores[main].capture20) : "–";
  $("rg-capture-lab").textContent = `of the real flood fell inside that zone (${potentialLabel(main, w)}; a random map: 20%)`;
  const warn = $("rg-warn");
  warn.replaceChildren(...(r.warnings || []).map((w) => el("li", {}, w)));
  warn.classList.toggle("hidden", !(r.warnings || []).length);
  $("rg-im-flood").src = r.images.flood;
  // potential maps: the main model first, the other two beside it for comparison
  const order = [main, ...POTENTIAL_KINDS.filter((k) => k !== main)];
  const panels = $("rg-im-flood").closest(".rg-panels");
  order.forEach((k) => {
    const img = $(`rg-im-${k}`), fig = img.closest("figure");
    img.src = r.images[`risk_${k}`] || "";
    fig.classList.toggle("hidden", !r.images[`risk_${k}`]);
    $(`rg-cap-${k}`).textContent = `Flood potential · ${potentialLabel(k, w)}${k === main ? ` · ${MAIN}` : ""}`;
    panels.appendChild(fig);
  });
  $("rg-a").src = r.images[`risk_${main}`]; $("rg-b").src = r.images.flood;
  $("rg-tag-a").textContent = `potential: ${mainLabel}`;
  if (r.scores) {
    const s = r.scores;
    $("rg-scores").replaceChildren(table([
      { label: "Model", render: (x) => x.label },
      { label: "AUC", num: true, render: (x) => fmt(x.auc) },
      { label: "In top 20%", num: true, render: (x) => pct(x.capture20) },
      { label: "AP", num: true, render: (x) => fmt(x.ap, 2) },
    ], [
      ...order.filter((k) => s[k]).map((k) => ({ label: `${potentialLabel(k, w)}${k === "cnn" ? " (3 seeds)" : ""}` +
        `${k === main ? ` · ${MAIN}` : ""}`, ...s[k], main: k === main })),
      ...(r.compare?.scores ? order.filter((k) => r.compare.scores[k]).map((k) => ({
        label: `${r.compare.label}: ${potentialLabel(k, w)}${k === "cnn" ? " (3 seeds)" : ""}`, ...r.compare.scores[k],
        compare: true })) : []),
      { label: "Random map", auc: 0.5, capture20: 0.2, ap: s.cnn.base_rate },
    ], { rowClass: (x) => (x.main ? "best" : x.compare ? "muted" : "") }));
    $("rg-score-note").classList.remove("hidden");
  } else {
    $("rg-scores").replaceChildren(el("p", { class: "note" }, "No flooded cells in the radar map, so there is nothing to score."));
  }
  const t = r.timings_s || {};
  const rows = Object.keys(STAGE_LABEL).filter((k) => k in t).map((k) => ({ k, s: t[k] }));
  $("rg-times").replaceChildren(table([
    { label: "Step", render: (x) => STAGE_LABEL[x.k] },
    { label: "Time", num: true, render: (x) => (x.k.startsWith("load") && x.s < 0.005 ? "already in memory"
      : x.s < 1 ? `${Math.round(x.s * 1000)} ms` : `${x.s.toFixed(1)} s`) },
  ], rows, { rowClass: (x) => (x.k === "total" ? "best" : "") }));
  $("rg-time-note").textContent = (r.cached
    ? `Shown from the saved result (read in ${Math.round(r.cache_ms)} ms). The times above are from the run that made it. `
    : "") + `Measured on ${String(r.device).toUpperCase()}${state.status?.gpu ? ` (${state.status.gpu})` : ""}.`;
  $("rg-dl").href = r.download; $("rg-dl").classList.remove("hidden");
}

async function runRegion(refresh = false) {
  const name = $("rg-select").value;
  if (!name) return;
  $("rg-run").disabled = $("rg-refresh").disabled = true;
  setMsg("rg-msg", refresh ? "Running everything again…" : "Running… (about 20 s the first time; then the result is saved)");
  try {
    const r = await api("/api/region/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, refresh }) });
    renderRegion(r);
    setMsg("rg-msg", r.cached ? "Saved result." : `Done in ${r.timings_s.total.toFixed(1)} s.`);
    const it = regionState.list.find((x) => x.name === name); if (it) it.cached = true;
  } catch (e) {
    setMsg("rg-msg", e.message, true);
  } finally {
    $("rg-run").disabled = $("rg-refresh").disabled = false;
  }
}

async function setupRegions() {
  bindCompare("rg-view", "rg-slider");
  let list = [];
  try { list = await api("/api/regions"); } catch (e) { setMsg("rg-msg", e.message, true); return; }
  regionState.list = list;
  if (!list.length) { setMsg("rg-msg", "No prepared areas: add data/regions/<name>/region.json."); return; }
  // regular areas first; cautionary cases (labels that are not really flood) in their own group at the bottom
  const regular = list.filter((r) => !r.cautionary), caution = list.filter((r) => r.cautionary);
  regular.forEach((r) => $("rg-select").appendChild(el("option", { value: r.name }, r.short || r.title || r.name)));
  caution.forEach((r) => {
    const g = el("optgroup", { label: r.cautionary_label || "Cautionary case" });
    g.appendChild(el("option", { value: r.name }, r.short || r.title || r.name));
    $("rg-select").appendChild(g);
  });
  $("rg-run").disabled = $("rg-refresh").disabled = false;
  $("rg-run").onclick = () => runRegion(false);
  $("rg-refresh").onclick = () => runRegion(true);
  $("rg-select").onchange = () => { const it = list.find((x) => x.name === $("rg-select").value); if (it?.cached) runRegion(false); };
  if (list[0].cached) runRegion(false);
}

// ------------------------------------------------------------------ does more data help?
async function renderMoreData() {
  const d = await fetch("assets/more_data_summary.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!d) return;
  $("more-data").classList.remove("hidden");
  const three = d.three_areas, pek = three.find((x) => x.test.startsWith("Pekalongan")), dem = three.find((x) => x.test.startsWith("Demak"));
  const pts = [
    `Adding a second area helped the CNN in ${d.improved_place_tests} of ${d.place_tests} tests in new places. The ` +
      `three-area model (Demak w1 + Cirebon + Karawang) was best in Pekalongan (CNN ${fmt(pek.cnn_main)} → ${fmt(pek.cnn_three)}), ` +
      `but did not help with Demak's own wave 2 (${fmt(dem.cnn_main)} → ${fmt(dem.cnn_three)}), perhaps because the much larger ` +
      `Karawang area dominates the training data.`,
    `Local history helps: a CNN trained on Cirebon's January flood predicted December's new flooding better than the Demak ` +
      `CNN (${fmt(d.local_history.cnn_main_new)} → ${fmt(d.local_history.cnn_local_new)}).`,
    `Rice-field labels hurt: without them, the CNN trained on Demak + Cirebon went from ${fmt(d.rice_labels.cnn_with_rice)} ` +
      `to ${fmt(d.rice_labels.cnn_without_rice)} in Karawang.`,
  ];
  $("md-points").replaceChildren(...pts.map((t) => el("li", {}, t)));
  const best = (r) => Math.max(r.cnn, r.logreg, r.ensemble);
  const cell = (r, k) => { const sp = el("span", {}, fmt(r[k])); if (r[k] === best(r)) sp.style.fontWeight = "650"; return sp; };
  $("md-six").replaceChildren(table([
    { label: "Test flood (main model, trained on Demak wave 1)", render: (r) => r.test },
    { label: `${potentialLabel("ensemble", 0.5)} · ${MAIN_TAG}`, num: true, render: (r) => cell(r, "ensemble") },
    { label: "CNN", num: true, render: (r) => cell(r, "cnn") },
    { label: "Logistic regression", num: true, render: (r) => cell(r, "logreg") },
  ], d.six));
  $("md-more").replaceChildren(table([
    { label: "Test flood", render: (r) => r.test },
    { label: "Trained on", render: (r) => r.train },
    { label: "CNN: Demak w1 → more", num: true, render: (r) => `${fmt(r.cnn_main)} → ${fmt(r.cnn_more)}` },
    { label: "Logistic regression: Demak w1 → more", num: true, render: (r) => `${fmt(r.lr_main)} → ${fmt(r.lr_more)}` },
  ], [...d.more_areas, ...d.three_areas.map((x) => ({ test: x.test, train: "Demak w1 + Cirebon + Karawang",
    cnn_main: x.cnn_main, cnn_more: x.cnn_three, lr_main: x.lr_main, lr_more: x.lr_three }))]));
}

// ------------------------------------------------------------------ boot
async function boot() {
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
    "Site data missing: run  python -m app.build_assets  and reload."), document.body.firstChild.nextSibling);

  const countries = [...new Set(state.chips.map((c) => c.country))].sort();
  countries.forEach((c) => $("f-country").appendChild(el("option", { value: c }, c)));
  ["f-country", "f-s2", "f-sort"].forEach((id) => $(id).addEventListener("change", renderChipList));
  renderChipList();
  if (state.chips.length) {
    const first = [...state.chips].filter((c) => c.has_s2).sort((a, b) => b.water_frac - a.water_frac)[0] || state.chips[0];
    selectChip(first);
  }
  $("run-btn").onclick = onRun;
  $("all-btn").onclick = onCompareAll;
  setupUpload();
  setupRegions();
  renderMoreData();
  applyTerms();
}
boot();
