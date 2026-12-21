# ============ PREPARE FELINES-1 FOR THE BROWSER (and optionally publish a website Space) ============
# Run in a NEW cell after the Hugging Face push cell has published Felines-1.
# Needs the HF_TOKEN_WRITE secret and Internet. It:
#   1. converts the published model to ONNX with 8-bit weights (about 58 MB) and checks it,
#   2. uploads model.onnx to your Felines-1 model repo,
#   3. if MAKE_SPACE is True, also publishes the website as a public Hugging Face Space.
# The main website is hosted on GitHub Pages: https://omdeepb69.github.io/Felines/
# A GPU is not needed for this cell.
PUBLISH = True            # False = build everything in /kaggle/working but upload nothing
REPO_NAME = "Felines-1"   # the model repo
MAKE_SPACE = False        # True = also host the website on huggingface.co/spaces/<you>/Felines-1
SPACE_NAME = "Felines-1"
SITE_URL = "https://omdeepb69.github.io/Felines/"   # linked from the model card

import importlib.util, os, re, subprocess, sys

for pkg in ("onnx", "onnxruntime", "onnxscript"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"
from huggingface_hub import HfApi, hf_hub_download

token = None
if PUBLISH:
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN_WRITE")
    except Exception:
        token = os.environ.get("HF_TOKEN_WRITE")
    assert token, "No HF_TOKEN_WRITE secret found. Add it under Add-ons -> Secrets and tick it for this notebook."
api = HfApi(token=token)
user = api.whoami()["name"] if PUBLISH else "YOUR-HF-USERNAME"
repo, space = f"{user}/{REPO_NAME}", f"{user}/{SPACE_NAME}"

# ---- 1. load Felines-1: the local folder from the push cell, else the published repo ----
local = f"{WORK}/{REPO_NAME}"
src = local if os.path.exists(f"{local}/model.safetensors") else None
code = f"{src}/felines.py" if src else hf_hub_download(repo, "felines.py", token=token)
spec = importlib.util.spec_from_file_location("felines", code)
felines = importlib.util.module_from_spec(spec); spec.loader.exec_module(felines)
net = felines.load(src or repo, device="cpu")
print("Loaded Felines-1 from", src or repo)

# ---- 2. export to ONNX and check it against PyTorch ----
EXPORTER = r'''import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto


class _Exportable(torch.nn.Module):
    """Same maths as SketchUNet.forward; average pooling by exact factors traces cleanly."""
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x, t, sk, loose):
        n = self.net
        e = n.emb(n.tmap(n.waves(t)) + n.lmap(n.waves(loose)))
        h, hs = n.inp(torch.cat([x, sk], 1)), []
        for l, stage in enumerate(n.down):
            h = h + n.sk[l](torch.nn.functional.avg_pool2d(sk, 2 ** l) if l else sk)
            for res, att in stage:
                h = att(res(h, e)); hs.append(h)
            h = n.ds[l](h)
        h = n.m2(n.ma(n.m1(h, e)), e)
        for i, stage in enumerate(n.up):
            for res, att in stage:
                h = att(res(torch.cat([h, hs.pop()], 1), e))
            if i + 1 < len(n.up):
                h = n.us[i](torch.nn.functional.interpolate(h, scale_factor=2.0, mode="nearest"))
        return n.out(torch.nn.functional.silu(n.outn(h)))


def export_onnx(net, path, opset=17, weights="fp16"):
    """Export SketchUNet to ONNX with fp32 maths. weights="fp16" halves the download;
    weights="int8" stores conv and linear weights as int8 with one scale per output channel
    (about a quarter of fp32) and dequantizes them inside the graph."""
    assert weights in ("fp16", "int8")
    net = _Exportable(net.float().cpu().eval()).eval()
    x = torch.randn(2, 3, 128, 128)
    t = torch.tensor([0.7, 0.7])
    sk = torch.zeros(2, 2, 128, 128)
    loose = torch.tensor([0.3, 1.0])
    tmp = path + ".fp32.onnx"
    with torch.no_grad():
        assert torch.allclose(net(x, t, sk, loose), net.net(x, t, sk, loose), atol=1e-4)
    torch.onnx.export(net, (x, t, sk, loose), tmp, dynamo=False, opset_version=opset,
                      input_names=["x", "t", "sketch", "loose"], output_names=["v"],
                      dynamic_axes={k: {0: "batch"} for k in ("x", "t", "sketch", "loose", "v")})
    m = onnx.load(tmp)
    g = m.graph
    casts, keep = [], []
    for init in g.initializer:
        if weights == "int8" and init.data_type == TensorProto.FLOAT and len(init.dims) >= 2 and np.prod(init.dims) >= 4096:
            w = numpy_helper.to_array(init)
            scale = np.abs(w.reshape(w.shape[0], -1)).max(1) / 127.0
            scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
            q = np.clip(np.round(w / scale.reshape(-1, *([1] * (w.ndim - 1)))), -127, 127).astype(np.int8)
            keep += [numpy_helper.from_array(q, init.name + "__q"), numpy_helper.from_array(scale, init.name + "__s"),
                     numpy_helper.from_array(np.zeros_like(q, shape=(w.shape[0],)), init.name + "__z")]
            casts.append(helper.make_node("DequantizeLinear", [init.name + "__q", init.name + "__s", init.name + "__z"],
                                          [init.name], axis=0, name=init.name + "__dq"))
        elif init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 256:
            arr = numpy_helper.to_array(init).astype(np.float16)
            h = numpy_helper.from_array(arr, init.name + "__f16")
            keep.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    import os
    os.remove(tmp)
    return path


def check_onnx(net, path, tol=2e-2):
    import onnxruntime as ort
    net = net.float().cpu().eval()
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 128, 128, generator=g)
    t = torch.tensor([0.9, 0.2])
    sk = (torch.rand(2, 2, 128, 128, generator=g) > 0.97).float()
    loose = torch.tensor([0.2, 1.0])
    with torch.no_grad():
        ref = net(x, t, sk, loose).numpy()
    out = s.run(None, {"x": x.numpy(), "t": t.numpy(), "sketch": sk.numpy(), "loose": loose.numpy()})[0]
    err = float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-6))
    assert err < tol, f"ONNX output differs from PyTorch (relative error {err:.4f})"
    return err
'''
exec(EXPORTER)
onnx_path = f"{WORK}/model.onnx"
export_onnx(net, onnx_path, weights="int8")
err = check_onnx(net, onnx_path, tol=0.1)
print(f"model.onnx: {os.path.getsize(onnx_path) / 1e6:.0f} MB, matches PyTorch (relative error {err:.5f})")

# ---- 3. the website ----
SITE = {
    'index.html': r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>Felines-1 · draw anything, get a cat</title>
  <meta name="description" content="Draw anything and a small diffusion model, running in your own browser, turns it into a cat.">
  <meta name="felines-model" content="https://huggingface.co/omdeep22/Felines-1/resolve/main/model.onnx">
  <meta name="theme-color" content="#7d7b78">
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22%3E%3Crect width=%2232%22 height=%2232%22 rx=%226%22 fill=%22%23171310%22/%3E%3Cpath d=%22M8 25V9l6 6h4l6-6v16%22 fill=%22none%22 stroke=%22%23fff%22 stroke-width=%222.6%22 stroke-linejoin=%22round%22/%3E%3C/svg%3E">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&display=swap">
  <link rel="stylesheet" href="style.css">
  <script type="module" src="app.js"></script>
</head>
<body>
  <canvas id="static" aria-hidden="true"></canvas>
  <a class="skip" href="#stage">Skip to the drawing</a>

  <header class="top">
    <span class="mark">Felines-1</span>
    <a class="plain" id="card-link" href="#">Model card</a>
  </header>

  <main class="layout">
    <section class="say" aria-labelledby="title">
      <h1 id="title" class="clear">
        <span class="line">Draw</span>
        <span class="line">anything.</span>
        <span class="small">It only knows cats.</span>
      </h1>

      <div class="clear panel controls">
        <div class="field">
          <label for="follow">How closely should it follow your lines?</label>
          <input id="follow" type="range" min="0" max="100" value="70" step="5" aria-describedby="follow-ends">
          <div class="ends" id="follow-ends"><span>Loosely</span><span>Closely</span></div>
        </div>

        <fieldset class="field">
          <legend>Care</legend>
          <div class="segmented">
            <label><input type="radio" name="care" value="12"> <span>Quick<small>12 steps</small></span></label>
            <label><input type="radio" name="care" value="30" checked> <span>Careful<small>30 steps</small></span></label>
          </div>
        </fieldset>

        <div class="actions">
          <button id="go" class="primary" type="button">Make it a cat</button>
          <button id="back" class="secondary" type="button" hidden>Back to my drawing</button>
        </div>
        <p id="status" class="status" role="status" aria-live="polite">Draw on the white square, or start from someone's doodle.</p>
      </div>
    </section>

    <section class="stage-wrap" aria-label="Drawing">
      <div class="stage clear" id="stage" tabindex="-1">
        <canvas id="pixels" width="128" height="128" aria-hidden="true"></canvas>
        <canvas id="ink" aria-label="Drawing area. Draw with a mouse, pen or finger." role="img"></canvas>
        <div class="readout" id="readout" hidden>
          <span><b id="t-val">1.00</b> noise left</span>
          <span>step <b id="step-val">0</b> of <b id="step-max">30</b></span>
        </div>
      </div>

      <div class="clear panel tools" role="toolbar" aria-label="Drawing tools">
        <div class="group">
          <button type="button" class="tool" id="pen" aria-pressed="true">Pen</button>
          <button type="button" class="tool" id="erase" aria-pressed="false">Eraser</button>
          <button type="button" class="tool" id="undo">Undo</button>
          <button type="button" class="tool" id="clear">Clear</button>
        </div>
        <div class="group result-only" hidden>
          <button type="button" class="tool" id="lines" aria-pressed="false">Show my lines</button>
          <button type="button" class="tool" id="save">Save PNG</button>
        </div>
      </div>

      <div class="clear panel doodles">
        <p class="label" id="doodle-label">Start from someone's doodle</p>
        <div class="chips" role="group" aria-labelledby="doodle-label" id="chips"></div>
        <p class="note">The rings that spread from your lines are what Felines-1 reads: how far each of its 128 × 128 pixels is from your nearest stroke.</p>
      </div>
    </section>

    <section class="litter clear panel" aria-labelledby="litter-title">
      <h2 id="litter-title">Your litter</h2>
      <p class="empty" id="litter-empty">Cats you make stay here, in this browser.</p>
      <ol class="cats" id="cats"></ol>
    </section>
  </main>

  <footer class="clear panel foot">
    <p>Felines-1 runs on your own device. The model, about 58&nbsp;MB, downloads once and stays in your browser; your drawings never leave this page.</p>
    <p>Trained from scratch on cat photos from AFHQ, Oxford-IIIT Pet and Microsoft Cats vs Dogs. Example doodles from <a href="https://github.com/googlecreativelab/quickdraw-dataset">Quick, Draw!</a> by Google, CC BY 4.0. Model licence CC BY-NC 4.0.</p>
  </footer>
</body>
</html>
''',

    'style.css': r''':root {
  color-scheme: light;
  --paper: oklch(1 0 0);
  --ink: oklch(0.17 0.01 60);
  --ink-soft: oklch(0.42 0.012 60);
  --ink-faint: oklch(0.62 0.01 60);
  --well: oklch(0.955 0.006 60);
  --well-strong: oklch(0.91 0.008 60);
  --tabby: oklch(0.7 0.15 58);
  --tabby-deep: oklch(0.52 0.13 52);
  --danger: oklch(0.55 0.19 28);
  --ring: oklch(0.6 0.15 58);

  --font: "Bricolage Grotesque", ui-sans-serif, system-ui, sans-serif;

  --space-1: 0.25rem; --space-2: 0.5rem; --space-3: 0.75rem; --space-4: 1rem;
  --space-6: 1.5rem; --space-8: 2rem; --space-12: 3rem; --space-16: 4rem;

  --grain: 8px;
  --radius-sm: 0.375rem;
  --radius-md: 0.625rem;

  --shadow-clear: 0 1px 0 oklch(0.3 0.01 60 / 0.25), 0 10px 30px -12px oklch(0.15 0.02 60 / 0.55);

  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);
  --dur-press: 120ms;
  --dur-hover: 150ms;
}

* { box-sizing: border-box; }
[hidden] { display: none !important; }

html { -webkit-text-size-adjust: 100%; }

body {
  margin: 0;
  min-height: 100dvh;
  font-family: var(--font);
  font-optical-sizing: auto;
  font-kerning: normal;
  color: var(--ink);
  background: oklch(0.55 0.01 60);
  line-height: 1.5;
}

#static {
  position: fixed;
  inset: 0;
  inline-size: 100%;
  block-size: 100%;
  image-rendering: pixelated;
  z-index: -1;
}

.skip {
  position: absolute;
  inset-inline-start: var(--space-4);
  inset-block-start: -4rem;
  background: var(--paper);
  color: var(--ink);
  padding: var(--space-2) var(--space-4);
  border-radius: var(--radius-sm);
  z-index: 10;
}
.skip:focus { inset-block-start: var(--space-4); }

.clear {
  background: var(--paper);
  box-shadow: var(--shadow-clear);
}

.panel {
  padding: var(--space-6);
  border-radius: var(--radius-sm);
}

.top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: var(--space-4);
  padding: var(--space-4) clamp(var(--space-4), 4vw, var(--space-12));
}
.mark {
  background: var(--ink);
  color: var(--paper);
  font-weight: 750;
  letter-spacing: -0.01em;
  padding: var(--space-1) var(--space-3);
  border-radius: var(--radius-sm);
}
.top .plain {
  background: var(--paper);
  padding: var(--space-1) var(--space-3);
  border-radius: var(--radius-sm);
}

a { color: inherit; text-underline-offset: 0.2em; text-decoration-thickness: 1px; }

.layout {
  display: grid;
  gap: var(--space-6);
  padding: 0 clamp(var(--space-4), 4vw, var(--space-12)) var(--space-8);
  grid-template-columns: 1fr;
  max-inline-size: 1440px;
  margin-inline: auto;
}

@media (min-width: 960px) {
  .layout {
    grid-template-columns: minmax(300px, 0.9fr) minmax(0, 1.25fr);
    grid-template-areas: "say stage" "litter litter";
    align-items: start;
    column-gap: clamp(var(--space-6), 4vw, var(--space-16));
  }
  .say { grid-area: say; position: sticky; top: var(--space-6); }
  .stage-wrap { grid-area: stage; }
  .litter { grid-area: litter; }
}

.say { display: grid; gap: var(--space-6); align-content: start; }

h1 {
  margin: 0;
  padding: var(--space-4) var(--space-6) var(--space-6);
  border-radius: var(--radius-sm);
  font-weight: 800;
  line-height: 0.88;
  letter-spacing: -0.045em;
  font-size: clamp(3.4rem, 8.4vw, 8.75rem);
  justify-self: start;
}
h1 .line { display: block; }
h1 .small {
  display: block;
  margin-block-start: var(--space-4);
  font-size: clamp(1.25rem, 2vw, 1.75rem);
  font-weight: 500;
  letter-spacing: -0.01em;
  line-height: 1.2;
  color: var(--ink-soft);
}

.controls { display: grid; gap: var(--space-6); }

.field { display: grid; gap: var(--space-2); margin: 0; padding: 0; border: 0; min-inline-size: 0; }
.field > label, legend {
  font-weight: 600;
  font-size: 1rem;
  padding: 0;
  margin-block-end: var(--space-2);
}

input[type="range"] {
  inline-size: 100%;
  accent-color: var(--ink);
  block-size: 2.75rem;
  margin: 0;
  cursor: pointer;
}
.ends {
  display: flex;
  justify-content: space-between;
  font-size: 0.875rem;
  color: var(--ink-soft);
  margin-block-start: calc(-1 * var(--space-2));
}

.segmented {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--space-1);
  background: var(--well);
  padding: var(--space-1);
  border-radius: var(--radius-md);
}
.segmented label { position: relative; cursor: pointer; }
.segmented input { position: absolute; opacity: 0; inset: 0; margin: 0; cursor: pointer; }
.segmented span {
  display: grid;
  min-block-size: 3rem;
  place-content: center;
  text-align: center;
  border-radius: calc(var(--radius-md) - var(--space-1));
  font-weight: 600;
  line-height: 1.15;
  transition: background-color var(--dur-hover) ease, box-shadow var(--dur-hover) ease;
}
.segmented small { font-weight: 400; font-size: 0.8125rem; color: var(--ink-soft); font-variant-numeric: tabular-nums; }
.segmented input:checked + span { background: var(--paper); box-shadow: 0 1px 2px oklch(0.2 0.02 60 / 0.18); }
.segmented input:focus-visible + span { outline: 2px solid var(--ring); outline-offset: 2px; }

.actions { display: flex; flex-wrap: wrap; gap: var(--space-3); }

button {
  font: inherit;
  color: inherit;
  cursor: pointer;
  border: 0;
  border-radius: var(--radius-md);
  min-block-size: 2.75rem;
  padding: 0 var(--space-4);
  transition: transform var(--dur-press) var(--ease-out), background-color var(--dur-hover) ease, color var(--dur-hover) ease;
}
button:active:not(:disabled) { transform: scale(0.97); }
button:disabled { cursor: not-allowed; opacity: 0.45; }
:focus-visible { outline: 2px solid var(--ring); outline-offset: 2px; }

.primary {
  background: var(--ink);
  color: var(--paper);
  font-weight: 700;
  font-size: 1.125rem;
  min-block-size: 3.5rem;
  padding: 0 var(--space-6);
  flex: 1 1 12rem;
}
.primary[data-busy="true"] { background: var(--tabby-deep); }
.secondary {
  background: var(--well);
  font-weight: 600;
  min-block-size: 3.5rem;
  flex: 1 1 9rem;
}
@media (hover: hover) and (pointer: fine) {
  .primary:hover:not(:disabled) { background: color-mix(in oklch, var(--ink) 82%, var(--tabby)); }
  .primary[data-busy="true"]:hover { background: color-mix(in oklch, var(--tabby-deep) 85%, black); }
  .secondary:hover, .tool:hover:not(:disabled):not([aria-pressed="true"]), .chips button:hover { background: var(--well-strong); }
  .tool[aria-pressed="true"]:hover { background: color-mix(in oklch, var(--ink) 85%, white); }
}

.status {
  margin: 0;
  min-block-size: 3em;
  font-size: 0.9375rem;
  color: var(--ink-soft);
  font-variant-numeric: tabular-nums;
  text-wrap: pretty;
}
.status[data-tone="error"] { color: var(--danger); }
.status button { min-block-size: 2rem; margin-inline-start: var(--space-2); background: var(--well); padding: 0 var(--space-3); }

.stage-wrap { display: grid; gap: var(--space-4); min-inline-size: 0; }

.stage {
  position: relative;
  inline-size: 100%;
  aspect-ratio: 1;
  max-inline-size: min(100%, calc(100dvh - 7rem));
  justify-self: center;
  border-radius: var(--radius-sm);
  overflow: hidden;
  touch-action: none;
  outline-offset: 4px;
}
.stage canvas { position: absolute; inset: 0; inline-size: 100%; block-size: 100%; }
#pixels { image-rendering: pixelated; }
#ink { cursor: crosshair; }
.stage[data-mode="result"] #ink,
.stage[data-mode="running"] #ink { cursor: default; }
.stage[data-tool="erase"] #ink { cursor: cell; }

.readout {
  position: absolute;
  inset-inline: var(--space-3);
  inset-block-end: var(--space-3);
  display: flex;
  justify-content: space-between;
  gap: var(--space-3);
  pointer-events: none;
  font-variant-numeric: tabular-nums;
  font-size: 0.9375rem;
}
.readout span {
  background: oklch(1 0 0 / 0.92);
  padding: var(--space-1) var(--space-3);
  border-radius: var(--radius-sm);
}
.readout b { font-weight: 700; }

.tools {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: var(--space-3);
  padding: var(--space-3);
}
.group { display: flex; flex-wrap: wrap; gap: var(--space-1); }
.tool { background: transparent; font-weight: 550; }
.tool[aria-pressed="true"] { background: var(--ink); color: var(--paper); }

.doodles { display: grid; gap: var(--space-3); }
.label { margin: 0; font-weight: 600; }
.chips { display: flex; flex-wrap: wrap; gap: var(--space-2); }
.chips button {
  background: var(--well);
  display: inline-flex;
  align-items: center;
  gap: var(--space-2);
  padding-inline: var(--space-2) var(--space-4);
}
.chips svg { inline-size: 2rem; block-size: 2rem; flex: none; }
.note {
  margin: 0;
  font-size: 0.875rem;
  color: var(--ink-soft);
  max-inline-size: 62ch;
  text-wrap: pretty;
}
.note::before {
  content: "";
  display: inline-block;
  inline-size: 0.75em;
  block-size: 0.75em;
  margin-inline-end: 0.4em;
  vertical-align: -0.05em;
  background: radial-gradient(circle, var(--tabby) 0 30%, transparent 32% 50%, var(--tabby) 52% 62%, transparent 64%);
}

.litter h2 {
  margin: 0 0 var(--space-3);
  font-size: clamp(1.5rem, 3vw, 2.25rem);
  letter-spacing: -0.03em;
  line-height: 1.1;
}
.empty { margin: 0; color: var(--ink-soft); }
.cats {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(112px, 1fr));
  gap: var(--space-3);
}
.cats button {
  display: block;
  inline-size: 100%;
  padding: 0;
  aspect-ratio: 1;
  border-radius: var(--radius-sm);
  overflow: hidden;
  background: var(--paper);
  box-shadow: inset 0 0 0 1px var(--well-strong);
}
.cats img { inline-size: 100%; block-size: 100%; image-rendering: pixelated; display: block; }
.cats li { animation: drop-in 260ms var(--ease-out); }
@keyframes drop-in { from { opacity: 0; transform: scale(0.94); } }

.foot {
  margin: 0 clamp(var(--space-4), 4vw, var(--space-12)) max(var(--space-6), env(safe-area-inset-bottom));
  max-inline-size: 1440px;
  font-size: 0.875rem;
  color: var(--ink-soft);
}
@media (min-width: 1536px) { .foot { margin-inline: auto; } }
.foot p { margin: 0; max-inline-size: 80ch; text-wrap: pretty; }
.foot p + p { margin-block-start: var(--space-2); }

@media (max-width: 959px) {
  .layout { gap: var(--space-4); }
  .say, .stage-wrap { display: contents; }
  h1 { order: 0; }
  .stage { order: 1; }
  .tools { order: 2; }
  .controls { order: 3; }
  .doodles { order: 4; }
  .litter { order: 5; }
  .panel { padding: var(--space-4); }
}

@media (prefers-reduced-motion: reduce) {
  button:active:not(:disabled) { transform: none; }
  .cats li { animation: none; }
}

@media (forced-colors: active) {
  .clear { border: 1px solid CanvasText; }
  .tool[aria-pressed="true"] { outline: 2px solid Highlight; }
}
''',

    'app.js': r'''const SIZE = 128;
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
''',

    'worker.js': r'''import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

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
''',

    'doodles.json': r'''{"cat":[[[[91,77,74,75,90,116,134,148,164,165,145],[47,67,82,110,132,134,127,116,90,67,40]],[[84,97,76,90,99,104,109,126,127,135,145,148],[49,49,7,10,16,32,35,32,21,0,16,35]],[[104,109],[72,72]],[[134,132],[63,68]],[[123,228,255,233,211],[89,40,45,53,57]],[[127,171,229,238,242],[100,73,72,72,77]],[[99,53,23,5,11],[96,77,76,82,84]],[[92,55,32,13,2],[102,97,97,100,107]],[[113,104],[88,108]]],[[[181,160,152,112,87,81,72,39,38,44,42],[34,25,25,32,41,26,15,0,7,22,61]],[[183,199,242,246,245,239,244,245,241,221,215,168,132,83,69,20,22,42],[35,23,4,11,28,68,86,108,115,136,147,166,189,169,155,72,69,61]],[[189,217,255],[99,96,98]],[[195,208,223],[124,136,157]],[[184,195,202],[136,155,177]],[[40,0],[92,100]],[[41,15,3],[111,169,187]],[[66,47],[148,194]],[[104,106],[82,91]],[[137,139],[89,92]]]],"car":[[[[25,2,1,10,27,41,53,71,83,84,92,114,128,141,143,137,124,109,77,31,18],[20,28,36,41,42,33,30,37,36,32,29,36,35,30,18,9,3,0,2,10,19]],[[46,28,26,29,62,71,71,65,44],[29,35,39,43,45,41,36,32,33]],[[105,92,86,110,115,115,98],[30,31,37,37,35,32,32]],[[105,109,149],[11,22,18]],[[125,130,130,125],[9,16,12,11]],[[197,180,171,165,164,182,191,202,207],[18,15,18,26,36,43,34,31,41]],[[206,217,219,228,236,238,253,255,251,238,183],[39,39,32,28,30,38,36,26,16,11,15]]]],"fish":[[[[3,7,16,39,90,130,136,141,141,135,123,97,63,27,7,0,0,7],[78,65,50,37,36,40,50,78,104,122,132,142,141,121,106,90,78,71]],[[141,142,158,188,247,252,255,251,245,239,216,204,180,155,142],[73,68,46,27,0,2,15,128,152,158,161,155,130,110,92]],[[9,29,143],[105,99,99]],[[64,57,50],[105,106,112]],[[111,91,88,88,91],[106,121,127,131,132]],[[122,108],[111,122]],[[40,26,23,30,47,51,50,35],[47,51,63,69,67,63,57,51]],[[32,38],[57,56]]]],"house":[[[[56,2],[14,87]],[[71,87,133,131,103,66,0],[0,30,92,97,106,111,108]],[[20,34,48,55],[122,193,243,255]],[[123,143,146,125,44],[111,188,234,242,244]],[[92,87,79,75,87,94,104],[250,242,219,183,188,200,244]],[[87,84,86,93,97,95],[162,179,185,184,174,152]],[[122,115],[14,90]],[[142,142],[40,40]]]],"teapot":[[[[185,193,211,237,251,255],[116,102,92,90,97,105]],[[255,249,245],[105,107,123]],[[244,237,221,215,202],[117,112,108,109,119]],[[213,205,204,196],[114,121,150,164]],[[179,169,138,116],[110,86,70,66]],[[53,79,105],[62,70,65]],[[50,53,62,75,94,103,106,108,105],[59,47,33,22,18,26,33,57,61]],[[83,93,94,88],[13,0,11,15]],[[50,34,17,0,3,17,33],[66,68,84,128,160,182,194]],[[31,45,46],[193,200,209]],[[50,32],[211,222]]]],"face":[[[[40,19,7,0,1,5,29,50,67,109,134,156,184,193,202,204,202,190,180,160,133,106,68,46,33],[18,48,79,111,155,172,218,239,247,255,255,249,228,214,188,137,121,92,72,41,14,1,0,13,25]],[[49,52,58,62,59,53,50,50,52,58,63,53],[69,80,81,75,59,59,64,78,84,85,77,72]],[[30,46,71],[45,39,36]],[[108,140,147,150],[29,31,34,39]],[[125,125,131,131,124,125,130,132,119],[67,74,73,67,67,74,74,68,67]],[[102,100],[114,117]],[[57,63,83,94,126,140,151,162],[169,183,204,208,209,200,185,149]]]]}''',
}
model_url = f"https://huggingface.co/{repo}/resolve/main/model.onnx"
site_dir = f"{WORK}/{SPACE_NAME}-site"
os.makedirs(site_dir, exist_ok=True)
for name, text in SITE.items():
    if name == "index.html":
        text = re.sub(r'(<meta name="felines-model" content=")[^"]*(")', lambda m: m.group(1) + model_url + m.group(2), text)
        assert model_url in text
    open(f"{site_dir}/{name}", "w").write(text)
open(f"{site_dir}/README.md", "w").write(f"""---
title: Felines-1
emoji: 🐈
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: true
license: cc-by-nc-4.0
short_description: Draw anything, get a cat. Runs in your browser.
models:
  - {repo}
---

Draw anything and [Felines-1](https://huggingface.co/{repo}) turns it into a cat. The model runs
in the visitor's own browser with ONNX Runtime Web (WebGPU, or the processor when WebGPU is missing).
""")
print("Website built in", site_dir, sorted(os.listdir(site_dir)))

# ---- 4. publish ----
if PUBLISH:
    api.upload_file(path_or_fileobj=onnx_path, path_in_repo="model.onnx", repo_id=repo,
                    commit_message="Add model.onnx for in-browser use")
    card = open(hf_hub_download(repo, "README.md", token=token)).read()
    link = f"**Try it in your browser:** {f'https://huggingface.co/spaces/{space}' if MAKE_SPACE else SITE_URL}"
    if link not in card:
        card = card.replace("# Felines-1 🐈\n", f"# Felines-1 🐈\n\n{link}\n", 1)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo,
                        commit_message="Link the website")
    print(f"\nmodel.onnx is live: {model_url}")
    if MAKE_SPACE:
        api.create_repo(space, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(folder_path=site_dir, repo_id=space, repo_type="space", commit_message="Felines-1 website")
        print(f"Website Space (public): https://huggingface.co/spaces/{space}")
    print(f"Website on GitHub Pages: {SITE_URL}")
else:
    print("\nPUBLISH = False, nothing uploaded.")
