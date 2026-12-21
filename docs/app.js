const SIZE = 128;
const PLANE = SIZE * SIZE;
const PEN = 2;
const LITTER_KEY = "felines-1-litter";
const LITTER_MAX = 24;
const TABBY = [226, 138, 58];

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const ink = $("ink");
const pixels = $("pixels");
const pctx = pixels.getContext("2d");
const ictx = ink.getContext("2d");
const go = $("go");
const back = $("back");
const statusEl = $("status");
const readout = $("readout");
const follow = $("follow");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

const params = new URLSearchParams(location.search);
const MODEL_URL = params.get("model") || document.querySelector('meta[name="felines-model"]').content;
const CONFIGURED = !MODEL_URL.includes("YOUR-HF-USERNAME");
$("card-link").href = MODEL_URL.replace(/\/resolve\/[^/]+\/model\.onnx(\?.*)?$/, "");

let strokes = [];
let undoStack = [];
let mode = "draw";
let tool = "pen";
let showLines = false;
let current = null;
let lastCat = null;
let runId = 0;
let activeRun = 0;
let careTouched = false;

/* ---------- the static: the model's starting point, as the page's ground ---------- */

function paintStatic() {
  const c = $("static");
  const grain = 8;
  const w = Math.ceil(innerWidth / grain);
  const h = Math.ceil(innerHeight / grain);
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  let s = (Math.random() * 2 ** 32) >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-9))) * Math.cos(2 * Math.PI * rand());
  for (let i = 0; i < w * h; i++) {
    const base = 120 + gauss() * 10;
    img.data[i * 4] = base + 4 + gauss() * 27;
    img.data[i * 4 + 1] = base + gauss() * 27;
    img.data[i * 4 + 2] = base - 4 + gauss() * 27;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/* ---------- what the model reads: lines + distance glow ---------- */

const raster = document.createElement("canvas");
raster.width = raster.height = SIZE;
const rctx = raster.getContext("2d", { willReadFrequently: true });

function rasterLines(list) {
  rctx.fillStyle = "#000";
  rctx.fillRect(0, 0, SIZE, SIZE);
  rctx.strokeStyle = "#fff";
  rctx.fillStyle = "#fff";
  rctx.lineWidth = PEN;
  rctx.lineCap = "round";
  rctx.lineJoin = "round";
  for (const s of list) {
    if (s.length === 1) {
      rctx.beginPath();
      rctx.arc(s[0][0] * SIZE, s[0][1] * SIZE, PEN / 2, 0, Math.PI * 2);
      rctx.fill();
      continue;
    }
    rctx.beginPath();
    rctx.moveTo(s[0][0] * SIZE, s[0][1] * SIZE);
    for (let i = 1; i < s.length; i++) rctx.lineTo(s[i][0] * SIZE, s[i][1] * SIZE);
    rctx.stroke();
  }
  const rgba = rctx.getImageData(0, 0, SIZE, SIZE).data;
  const lines = new Uint8Array(PLANE);
  for (let i = 0; i < PLANE; i++) lines[i] = rgba[i * 4];
  return lines;
}

function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

function distanceToInk(lines) {
  const INF = 1e12;
  const g = new Float64Array(PLANE);
  let any = false;
  for (let i = 0; i < PLANE; i++) {
    const on = lines[i] >= 100;
    any ||= on;
    g[i] = on ? 0 : INF;
  }
  if (!any) return null;
  const f = new Float64Array(SIZE);
  const d = new Float64Array(SIZE);
  const v = new Int32Array(SIZE);
  const z = new Float64Array(SIZE + 1);
  for (let x = 0; x < SIZE; x++) {
    for (let y = 0; y < SIZE; y++) f[y] = g[y * SIZE + x];
    edt1d(f, SIZE, d, v, z);
    for (let y = 0; y < SIZE; y++) g[y * SIZE + x] = d[y];
  }
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) f[x] = g[y * SIZE + x];
    edt1d(f, SIZE, d, v, z);
    for (let x = 0; x < SIZE; x++) g[y * SIZE + x] = Math.sqrt(d[x]);
  }
  return g;
}

function buildSketch(list = strokes) {
  const lines = rasterLines(list);
  const dist = distanceToInk(lines);
  const out = new Uint8Array(2 * PLANE);
  out.set(lines, 0);
  if (dist) for (let i = 0; i < PLANE; i++) out[PLANE + i] = Math.floor(255 * Math.exp(-dist[i] / 10));
  return { sketch: out, dist };
}

function paintGlow() {
  const { dist } = buildSketch();
  const img = pctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < PLANE; i++) {
    let a = 0;
    if (dist) {
      const d = dist[i];
      a = Math.exp(-d / 10) * 0.42;
      if (Math.floor(d / 3) % 2 === 1) a *= 0.35;
    }
    img.data[i * 4] = 255 + (TABBY[0] - 255) * a;
    img.data[i * 4 + 1] = 255 + (TABBY[1] - 255) * a;
    img.data[i * 4 + 2] = 255 + (TABBY[2] - 255) * a;
    img.data[i * 4 + 3] = 255;
  }
  pctx.putImageData(img, 0, 0);
}

let glowQueued = false;
function queueGlow() {
  if (glowQueued) return;
  glowQueued = true;
  requestAnimationFrame(() => {
    glowQueued = false;
    if (mode === "draw") paintGlow();
  });
}

/* ---------- drawing ---------- */

function sizeInk() {
  const r = stage.getBoundingClientRect();
  const dpr = Math.min(devicePixelRatio || 1, 2);
  ink.width = Math.round(r.width * dpr);
  ink.height = Math.round(r.height * dpr);
  renderInk();
}

function renderInk(list = strokes) {
  const w = ink.width;
  ictx.clearRect(0, 0, w, ink.height);
  if (mode === "result" && !showLines) return;
  const faint = mode !== "draw";
  ictx.strokeStyle = faint ? "rgb(226 138 58 / 0.9)" : "oklch(0.17 0.01 60)";
  ictx.fillStyle = ictx.strokeStyle;
  ictx.lineWidth = (faint ? 0.5 : 1) * (PEN / SIZE) * w;
  ictx.lineCap = "round";
  ictx.lineJoin = "round";
  for (const s of list) {
    ictx.beginPath();
    if (s.length === 1) {
      ictx.arc(s[0][0] * w, s[0][1] * w, ictx.lineWidth / 2, 0, Math.PI * 2);
      ictx.fill();
      continue;
    }
    ictx.moveTo(s[0][0] * w, s[0][1] * w);
    for (let i = 1; i < s.length; i++) ictx.lineTo(s[i][0] * w, s[i][1] * w);
    ictx.stroke();
  }
}

function pointFrom(e) {
  const r = ink.getBoundingClientRect();
  return [
    Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
    Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
  ];
}

function remember() {
  undoStack.push(strokes.slice());
  if (undoStack.length > 80) undoStack.shift();
}

function eraseAt(p) {
  const r2 = 0.03 * 0.03;
  const keep = strokes.filter((s) => !s.some(([x, y]) => (x - p[0]) ** 2 + (y - p[1]) ** 2 < r2));
  if (keep.length !== strokes.length) {
    strokes = keep;
    renderInk();
    queueGlow();
  }
}

ink.addEventListener("pointerdown", (e) => {
  if (mode === "running") return;
  if (e.button !== 0 && e.pointerType === "mouse") return;
  ensureModel();
  if (mode === "result") toDraw();
  e.preventDefault();
  ink.setPointerCapture(e.pointerId);
  remember();
  const p = pointFrom(e);
  if (tool === "erase") {
    current = "erase";
    eraseAt(p);
    return;
  }
  current = [p];
  strokes = [...strokes, current];
  renderInk();
  queueGlow();
});

ink.addEventListener("pointermove", (e) => {
  if (!current) return;
  const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const ev of events.length ? events : [e]) {
    const p = pointFrom(ev);
    if (current === "erase") {
      eraseAt(p);
      continue;
    }
    const last = current[current.length - 1];
    if ((p[0] - last[0]) ** 2 + (p[1] - last[1]) ** 2 > 0.0025 ** 2) current.push(p);
  }
  if (current !== "erase") {
    renderInk();
    queueGlow();
  }
});

function endStroke() {
  if (!current) return;
  current = null;
  queueGlow();
  updateButtons();
}
ink.addEventListener("pointerup", endStroke);
ink.addEventListener("pointercancel", endStroke);

function setTool(next) {
  tool = next;
  stage.dataset.tool = next;
  $("pen").setAttribute("aria-pressed", String(next === "pen"));
  $("erase").setAttribute("aria-pressed", String(next === "erase"));
}
$("pen").addEventListener("click", () => setTool("pen"));
$("erase").addEventListener("click", () => setTool("erase"));

function undo() {
  if (mode === "running" || !undoStack.length) return;
  if (mode === "result") toDraw();
  strokes = undoStack.pop();
  renderInk();
  queueGlow();
  updateButtons();
}
$("undo").addEventListener("click", undo);
$("clear").addEventListener("click", () => {
  if (mode === "running" || !strokes.length) return;
  if (mode === "result") toDraw();
  remember();
  strokes = [];
  renderInk();
  queueGlow();
  updateButtons();
  say("Cleared. Undo brings it back.");
});
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && !(e.target instanceof HTMLInputElement)) {
    e.preventDefault();
    undo();
  }
});

/* ---------- other people's doodles ---------- */

function fitDoodle(drawing) {
  const xs = drawing.flatMap((s) => s[0]);
  const ys = drawing.flatMap((s) => s[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const k = 0.78 / Math.max(1, x1 - x0, y1 - y0);
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  return drawing.map(([sx, sy]) => sx.map((x, i) => [0.5 + (x - cx) * k, 0.5 + (sy[i] - cy) * k]));
}

function doodleIcon(list) {
  const path = list.map((s) => "M" + s.map(([x, y]) => `${(x * 32).toFixed(1)} ${(y * 32).toFixed(1)}`).join("L")).join("");
  return `<svg viewBox="0 0 32 32" aria-hidden="true"><path d="${path}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function playDoodle(list) {
  ensureModel();
  if (mode === "running") return;
  if (mode === "result") toDraw();
  remember();
  if (reduceMotion.matches) {
    strokes = list;
    renderInk();
    queueGlow();
    updateButtons();
    return;
  }
  const total = list.reduce((n, s) => n + s.length, 0);
  const started = performance.now();
  const duration = 650;
  strokes = [];
  const tick = (now) => {
    const shown = Math.ceil(Math.min(1, (now - started) / duration) * total);
    let left = shown;
    const partial = [];
    for (const s of list) {
      if (left <= 0) break;
      partial.push(s.slice(0, left));
      left -= s.length;
    }
    strokes = partial;
    renderInk();
    queueGlow();
    if (shown < total) requestAnimationFrame(tick);
    else {
      strokes = list;
      updateButtons();
    }
  };
  requestAnimationFrame(tick);
}

async function loadDoodles() {
  const names = { cat: "a cat", car: "a car", fish: "a fish", house: "a house", teapot: "a teapot", face: "a face" };
  try {
    const data = await (await fetch("doodles.json")).json();
    const chips = $("chips");
    for (const [word, drawings] of Object.entries(data)) {
      drawings.forEach((d, i) => {
        const list = fitDoodle(d);
        const b = document.createElement("button");
        b.type = "button";
        b.innerHTML = `${doodleIcon(list)}<span>${word}${drawings.length > 1 ? " " + (i + 1) : ""}</span>`;
        b.setAttribute("aria-label", `Use someone's doodle of ${names[word] || word}`);
        b.addEventListener("click", () => playDoodle(list));
        chips.append(b);
      });
    }
  } catch {
    $("chips").textContent = "The example doodles could not be loaded.";
  }
}

/* ---------- the model, in a worker ---------- */

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
let modelState = "idle";
let backend = null;
let waitingToRun = false;

function say(text, tone) {
  statusEl.textContent = text;
  if (tone) statusEl.dataset.tone = tone;
  else delete statusEl.dataset.tone;
}

function mb(n) {
  return (n / 1e6).toFixed(0);
}

function ensureModel() {
  if (!CONFIGURED) {
    say("This page is not connected to a model yet: set its felines-model address.", "error");
    return false;
  }
  if (modelState === "idle" || modelState === "failed") {
    modelState = "loading";
    say("Fetching Felines-1…");
    worker.postMessage({ type: "load", url: MODEL_URL, prefer: params.get("backend") });
  }
  return true;
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    if (m.phase === "download")
      say(m.total ? `Downloading Felines-1: ${mb(m.loaded)} of ${mb(m.total)} MB. You can keep drawing.` : `Downloading Felines-1: ${mb(m.loaded)} MB.`);
    else if (m.phase === "cache") say("Loading Felines-1 from this browser…");
    else if (m.phase === "compile") say("Preparing it for your device…");
  } else if (m.type === "ready") {
    modelState = "ready";
    backend = m.backend;
    if (backend === "wasm" && !careTouched) document.querySelector('input[name="care"][value="12"]').checked = true;
    say(
      backend === "webgpu"
        ? "Ready, running on your graphics card."
        : "Ready, running on your processor because this browser has no WebGPU. Expect about 2 minutes per cat with Quick, 4 to 5 with Careful."
    );
    if (waitingToRun) {
      waitingToRun = false;
      start();
    }
    updateButtons();
  } else if (m.type === "step" && m.id === activeRun) {
    showRGBA(m.rgba);
    $("t-val").textContent = m.t.toFixed(2);
    $("step-val").textContent = m.i;
    $("step-max").textContent = m.n;
  } else if (m.type === "done" && m.id === activeRun) {
    showRGBA(m.rgba);
    lastCat = { png: pixels.toDataURL("image/png"), strokes: strokes.slice() };
    addToLitter(lastCat);
    setMode("result");
    say(`Done in ${(m.ms / 1000).toFixed(1)} s. Ask for another, or change how closely it follows.`);
  } else if (m.type === "cancelled" && m.id === activeRun) {
    toDraw();
    say("Stopped.");
  } else if (m.type === "error") {
    if (m.stage === "load") {
      modelState = "failed";
      waitingToRun = false;
      setMode("draw");
      statusEl.dataset.tone = "error";
      statusEl.textContent = `Felines-1 could not start: ${m.message} `;
      const retry = document.createElement("button");
      retry.type = "button";
      retry.textContent = "Try again";
      retry.addEventListener("click", ensureModel);
      statusEl.append(retry);
    } else if (m.id === activeRun) {
      toDraw();
      say(`Something went wrong while drawing the cat: ${m.message}`, "error");
    }
    updateButtons();
  }
};

function showRGBA(rgba) {
  pctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), SIZE, SIZE), 0, 0);
}

function care() {
  return Number(document.querySelector('input[name="care"]:checked').value);
}
document.querySelectorAll('input[name="care"]').forEach((r) => r.addEventListener("change", () => (careTouched = true)));

function start() {
  const { sketch } = buildSketch();
  activeRun = ++runId;
  const steps = care();
  setMode("running");
  $("step-max").textContent = steps;
  say(strokes.length ? "Turning your lines into a cat…" : "Nothing drawn, so it picks a cat of its own…");
  worker.postMessage(
    {
      type: "run",
      id: activeRun,
      sketch,
      loose: 1 - Number(follow.value) / 100,
      steps,
      guidance: 2,
      seed: (Math.random() * 2 ** 32) >>> 0,
    },
    [sketch.buffer]
  );
}

go.addEventListener("click", () => {
  if (mode === "running") {
    if (waitingToRun) {
      waitingToRun = false;
      setMode("draw");
      say("Stopped. The model keeps downloading in the background.");
    } else worker.postMessage({ type: "cancel", id: activeRun });
    return;
  }
  if (!ensureModel()) return;
  if (mode === "result") toDraw();
  if (modelState !== "ready") {
    waitingToRun = true;
    setMode("running");
    return;
  }
  start();
});

back.addEventListener("click", () => {
  toDraw();
  say("Your drawing is back. Change it, or make another cat.");
});

$("lines").addEventListener("click", () => {
  showLines = !showLines;
  $("lines").setAttribute("aria-pressed", String(showLines));
  renderInk();
});

$("save").addEventListener("click", () => {
  if (!lastCat) return;
  const big = document.createElement("canvas");
  big.width = big.height = 512;
  const b = big.getContext("2d");
  b.imageSmoothingEnabled = false;
  b.drawImage(pixels, 0, 0, 512, 512);
  big.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "felines-1-cat.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });
});

/* ---------- modes ---------- */

function setMode(next) {
  mode = next;
  stage.dataset.mode = next;
  readout.hidden = next !== "running" || waitingToRun;
  document.querySelector(".result-only").hidden = next !== "result";
  back.hidden = next !== "result";
  go.dataset.busy = String(next === "running");
  go.textContent = next === "running" ? "Stop" : next === "result" ? "Another cat" : "Make it a cat";
  for (const id of ["pen", "erase", "undo", "clear"]) $(id).disabled = next === "running";
  if (next === "running" && waitingToRun) say("Waiting for the model to finish downloading, then it starts by itself.");
  renderInk();
  updateButtons();
}

function toDraw() {
  showLines = false;
  $("lines").setAttribute("aria-pressed", "false");
  setMode("draw");
  paintGlow();
}

function updateButtons() {
  $("undo").disabled = mode === "running" || !undoStack.length;
  $("clear").disabled = mode === "running" || !strokes.length;
}

/* ---------- the litter ---------- */

function readLitter() {
  try {
    return JSON.parse(localStorage.getItem(LITTER_KEY)) || [];
  } catch {
    return [];
  }
}

function renderLitter() {
  const list = readLitter();
  const ol = $("cats");
  ol.textContent = "";
  $("litter-empty").hidden = list.length > 0;
  list.forEach((cat, i) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-label", `Open cat ${list.length - i}`);
    const img = new Image(128, 128);
    img.src = cat.png;
    img.alt = "";
    b.append(img);
    b.addEventListener("click", () => openCat(cat));
    li.append(b);
    ol.append(li);
  });
}

function addToLitter(cat) {
  const list = [cat, ...readLitter()].slice(0, LITTER_MAX);
  try {
    localStorage.setItem(LITTER_KEY, JSON.stringify(list));
  } catch {
    /* storage full: the cat stays on screen */
  }
  renderLitter();
}

function openCat(cat) {
  if (mode === "running") return;
  const img = new Image();
  img.onload = () => {
    remember();
    strokes = cat.strokes;
    lastCat = cat;
    pctx.drawImage(img, 0, 0);
    setMode("result");
    say("An earlier cat, with the drawing it came from.");
    stage.scrollIntoView({ block: "nearest", behavior: reduceMotion.matches ? "auto" : "smooth" });
  };
  img.src = cat.png;
}

/* ---------- start ---------- */

paintStatic();
let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    paintStatic();
    sizeInk();
  }, 150);
});
new ResizeObserver(sizeInk).observe(stage);
setTool("pen");
setMode("draw");
paintGlow();
renderLitter();
loadDoodles();
if (!CONFIGURED) say("This page is not connected to a model yet: set its felines-model address.", "error");
