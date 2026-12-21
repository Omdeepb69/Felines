import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

const CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const SIZE = 128;
const PLANE = SIZE * SIZE;
const CACHE = "felines-1-model";

ort.env.wasm.wasmPaths = CDN;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let session = null;
let backend = null;
let cancelled = new Set();

function post(type, data = {}, transfer = []) {
  self.postMessage({ type, ...data }, transfer);
}

async function fetchModel(url) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) {
      post("progress", { phase: "cache" });
      return new Uint8Array(await hit.arrayBuffer());
    }
  } catch {
    cache = null;
  }
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) throw new Error(`The model could not be downloaded (HTTP ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    const now = performance.now();
    if (now - last > 120) {
      post("progress", { phase: "download", loaded, total });
      last = now;
    }
  }
  const bytes = new Uint8Array(loaded);
  let at = 0;
  for (const p of parts) {
    bytes.set(p, at);
    at += p.length;
  }
  post("progress", { phase: "download", loaded, total: total || loaded });
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } }));
    } catch {
      /* storage full or private mode: the model still works for this visit */
    }
  }
  return bytes;
}

async function load(url, prefer) {
  const bytes = await fetchModel(url);
  post("progress", { phase: "compile" });
  const order = prefer === "wasm" || !("gpu" in navigator) ? ["wasm"] : ["webgpu", "wasm"];
  let lastError = null;
  for (const ep of order) {
    try {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
      backend = ep;
      await warmUp();
      post("ready", { backend });
      return;
    } catch (e) {
      lastError = e;
      session = null;
    }
  }
  throw lastError || new Error("No way to run the model was found in this browser.");
}

async function warmUp() {
  const n = 1;
  await session.run({
    x: new ort.Tensor("float32", new Float32Array(n * 3 * PLANE), [n, 3, SIZE, SIZE]),
    t: new ort.Tensor("float32", new Float32Array([0.5]), [n]),
    sketch: new ort.Tensor("float32", new Float32Array(n * 2 * PLANE), [n, 2, SIZE, SIZE]),
    loose: new ort.Tensor("float32", new Float32Array([1]), [n]),
  });
}

function gaussian(seed) {
  let a = seed >>> 0 || 1;
  const rand = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    const u = Math.max(rand(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  };
}

function toRGBA(x) {
  const out = new Uint8ClampedArray(PLANE * 4);
  for (let i = 0; i < PLANE; i++) {
    out[i * 4] = (x[i] + 1) * 127.5;
    out[i * 4 + 1] = (x[PLANE + i] + 1) * 127.5;
    out[i * 4 + 2] = (x[2 * PLANE + i] + 1) * 127.5;
    out[i * 4 + 3] = 255;
  }
  return out;
}

async function run({ id, sketch, loose, steps, guidance, seed }) {
  const noise = gaussian(seed);
  const x = new Float32Array(3 * PLANE);
  for (let i = 0; i < x.length; i++) x[i] = noise();

  const sk = new Float32Array(2 * 2 * PLANE);
  for (let i = 0; i < 2 * PLANE; i++) sk[i] = sketch[i] / 255;
  const skT = new ort.Tensor("float32", sk, [2, 2, SIZE, SIZE]);
  const looseT = new ort.Tensor("float32", new Float32Array([loose, 1]), [2]);
  const pair = new Float32Array(2 * 3 * PLANE);

  async function velocity(state, t) {
    pair.set(state, 0);
    pair.set(state, 3 * PLANE);
    const out = await session.run({
      x: new ort.Tensor("float32", pair, [2, 3, SIZE, SIZE]),
      t: new ort.Tensor("float32", new Float32Array([t, t]), [2]),
      sketch: skT,
      loose: looseT,
    });
    const v = out.v.data;
    const g = t < 0.95 ? guidance : 1;
    const res = new Float32Array(3 * PLANE);
    for (let i = 0; i < res.length; i++) {
      const a = v[i];
      const b = v[3 * PLANE + i];
      res[i] = b + g * (a - b);
    }
    out.v.dispose?.();
    return res;
  }

  const ts = [];
  for (let i = 0; i <= steps; i++) {
    const u = 1 - i / steps;
    ts.push((1.5 * u) / (1 + 0.5 * u));
  }
  post("step", { id, i: 0, n: steps, t: 1, rgba: toRGBA(x) });

  const started = performance.now();
  for (let i = 0; i < steps; i++) {
    if (cancelled.has(id)) {
      cancelled.delete(id);
      post("cancelled", { id });
      return;
    }
    const a = ts[i];
    const b = ts[i + 1];
    const v = await velocity(x, a);
    const dt = b - a;
    if (b === 0) {
      for (let k = 0; k < x.length; k++) x[k] += dt * v[k];
    } else {
      const x2 = new Float32Array(x.length);
      for (let k = 0; k < x.length; k++) x2[k] = x[k] + dt * v[k];
      const v2 = await velocity(x2, b);
      for (let k = 0; k < x.length; k++) x[k] += (dt * (v[k] + v2[k])) / 2;
    }
    const shown = new Float32Array(x.length);
    for (let k = 0; k < x.length; k++) shown[k] = Math.max(-1, Math.min(1, x[k]));
    const rgba = toRGBA(shown);
    post("step", { id, i: i + 1, n: steps, t: b, rgba, ms: performance.now() - started }, [rgba.buffer]);
  }
  for (let k = 0; k < x.length; k++) x[k] = Math.max(-1, Math.min(1, x[k]));
  const rgba = toRGBA(x);
  post("done", { id, rgba, ms: performance.now() - started }, [rgba.buffer]);
}

let queue = Promise.resolve();

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "load") {
    load(msg.url, msg.prefer).catch((err) => post("error", { stage: "load", message: String(err?.message || err) }));
  } else if (msg.type === "run") {
    queue = queue.then(() =>
      run(msg).catch((err) => post("error", { stage: "run", id: msg.id, message: String(err?.message || err) }))
    );
  } else if (msg.type === "cancel") {
    cancelled.add(msg.id);
  }
};
