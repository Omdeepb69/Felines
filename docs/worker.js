const SIZE = 128;
const PLANE = SIZE * SIZE;
const CACHE = "felines-1-model";

const THREADS = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;

let ort = null;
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

async function hasGPU() {
  try {
    return !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
  } catch {
    return false;
  }
}

async function load(url, prefer) {
  const gpu = prefer !== "wasm" && (await hasGPU());
  ort = await import(gpu ? "./ort/ort.webgpu.min.mjs" : "./ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
  ort.env.wasm.numThreads = THREADS;
  const bytes = await fetchModel(url);
  post("progress", { phase: "compile" });
  const open = async (ep) => {
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: [ep],
      graphOptimizationLevel: "all",
      enableCpuMemArena: false,
    });
    backend = ep;
    return warmUp();
  };
  const close = async () => {
    try {
      await session?.release();
    } catch {
      /* already gone */
    }
    session = null;
  };
  const ready = (msPerEval) =>
    post("ready", { backend, threads: backend === "wasm" ? THREADS : 0, isolated: self.crossOriginIsolated, msPerEval });

  let gpuMs = Infinity;
  if (gpu) {
    try {
      gpuMs = await open("webgpu");
      if (gpuMs <= GPU_SLOW_MS) return ready(gpuMs);
      post("progress", { phase: "compare" });
      await close();
    } catch {
      await close();
    }
  }
  let cpuMs;
  try {
    cpuMs = await open("wasm");
  } catch (e) {
    await close();
    if (gpuMs === Infinity) throw e;
    return ready(await open("webgpu"));
  }
  if (cpuMs <= gpuMs * 1.2) return ready(cpuMs);
  await close();
  return ready(await open("webgpu"));
}

// A graphics chip slower than this per guided call is timed against the processor.
const GPU_SLOW_MS = 1500;

function feeds(n, x, t, sketch, loose) {
  return {
    x: new ort.Tensor("float32", x, [n, 3, SIZE, SIZE]),
    t: new ort.Tensor("float32", new Float32Array(n).fill(t), [n]),
    sketch: new ort.Tensor("float32", sketch, [n, 2, SIZE, SIZE]),
    loose: new ort.Tensor("float32", loose, [n]),
  };
}

async function timed(n) {
  const started = performance.now();
  const out = await session.run(feeds(n, new Float32Array(n * 3 * PLANE), 0.5, new Float32Array(n * 2 * PLANE), new Float32Array(n).fill(1)));
  out.v.dispose?.();
  return performance.now() - started;
}

// Returns how long one guided model call (two images) takes on this device, in ms.
async function warmUp() {
  await timed(1);
  if (backend === "webgpu") return 2 * (await timed(1));
  return timed(2);
}

const pause = (ms) => new Promise((r) => setTimeout(r, ms));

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

// Heun sampler with classifier-free guidance on the sketch. Guidance is only applied while
// t >= interval (the noisy part, where it shapes the cat); below that one conditional call is used.
async function run({ id, sketch, loose, steps, guidance, interval, seed }) {
  const noise = gaussian(seed);
  const x = new Float32Array(3 * PLANE);
  for (let i = 0; i < x.length; i++) x[i] = noise();

  const sk = new Float32Array(2 * PLANE);
  for (let i = 0; i < sk.length; i++) sk[i] = sketch[i] / 255;
  const blank = new Float32Array(2 * PLANE);
  const sk2 = new Float32Array(4 * PLANE);
  sk2.set(sk, 0);
  const gpu = backend === "webgpu";
  const pair = new Float32Array(2 * 3 * PLANE);
  let calls = 0;

  async function call(n, state, t, sketches, looses) {
    if (cancelled.has(id)) throw CANCEL;
    const out = await session.run(feeds(n, state, t, sketches, looses));
    const v = out.v.data.slice();
    out.v.dispose?.();
    calls++;
    await pause(gpu ? 8 : 0);
    return v;
  }

  async function velocity(state, t) {
    const guided = t < 0.95 && t >= interval && guidance !== 1;
    if (!guided) return call(1, state, t, sk, new Float32Array([loose]));
    let a, b;
    if (gpu) {
      a = await call(1, state, t, sk, new Float32Array([loose]));
      b = await call(1, state, t, blank, new Float32Array([1]));
    } else {
      pair.set(state, 0);
      pair.set(state, 3 * PLANE);
      const v = await call(2, pair, t, sk2, new Float32Array([loose, 1]));
      a = v.subarray(0, 3 * PLANE);
      b = v.subarray(3 * PLANE);
    }
    const res = new Float32Array(3 * PLANE);
    for (let i = 0; i < res.length; i++) res[i] = b[i] + guidance * (a[i] - b[i]);
    return res;
  }

  const ts = [];
  for (let i = 0; i <= steps; i++) {
    const u = 1 - i / steps;
    ts.push((1.5 * u) / (1 + 0.5 * u));
  }
  post("step", { id, i: 0, n: steps, t: 1, rgba: toRGBA(x) });

  const started = performance.now();
  try {
    for (let i = 0; i < steps; i++) {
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
  } catch (err) {
    if (err !== CANCEL) throw err;
    cancelled.delete(id);
    post("cancelled", { id });
    return;
  }
  for (let k = 0; k < x.length; k++) x[k] = Math.max(-1, Math.min(1, x[k]));
  const rgba = toRGBA(x);
  post("done", { id, rgba, ms: performance.now() - started, calls }, [rgba.buffer]);
}

const CANCEL = Symbol("cancel");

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
