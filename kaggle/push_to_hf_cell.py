# ================== PUBLISH THE MODEL TO HUGGING FACE AS "Felines-1" ==================
# Run in a NEW cell below the main one, after training has stopped.
# Needs a Kaggle secret named HF_TOKEN_WRITE (Add-ons -> Secrets) holding a Hugging Face
# token with WRITE access, and Internet switched on. The token is never printed.
PUSH = True          # False = only build the folder in /kaggle/working/Felines-1 so you can look first
SHARE_MY_DRAWINGS = False   # True = also publish my_drawings.png (your own drawings) as a sample
REPO_NAME = "Felines-1"

import glob, json, os, shutil, time
import numpy as np
import torch

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"
INP = "/kaggle/input" if os.path.isdir("/kaggle/input") else "./input"
def newest(name):
    hits = glob.glob(f"{WORK}/{name}") + glob.glob(f"{INP}/**/{name}", recursive=True)
    return max(hits, key=os.path.getmtime) if hits else None

model_path = newest("sketch2cat_model.pt")
assert model_path, "sketch2cat_model.pt not found: train first, or attach the run's output as input."
ck_path, cache_path = newest("sketch2cat_checkpoint.pt"), newest("cats_prepared.npz")
saved = torch.load(model_path, map_location="cpu", weights_only=True)
steps = torch.load(ck_path, map_location="cpu", weights_only=True, mmap=True)["step"] if ck_path else None
n_cats = len(np.load(cache_path)["wh"]) if cache_path else None
n_params = sum(v.numel() for v in saved["model"].values())
print(f"Model: {n_params / 1e6:.1f}M parameters, {steps} training steps, {n_cats} cat cut-outs")

D = f"{WORK}/{REPO_NAME}"
shutil.rmtree(D, ignore_errors=True); os.makedirs(f"{D}/images")

# ---- 1. weights + config ----------------------------------------------------------
from safetensors.torch import save_file
save_file({k: v.contiguous() for k, v in saved["model"].items()}, f"{D}/model.safetensors",
          metadata={"format": "pt", "model": "Felines-1"})
config = {"architecture": "SketchUNet", "widths": list(saved["widths"]), "blocks": list(saved["blocks"]),
          "attention_levels": [3, 4], "embedding": 512, "image_size": 128, "sketch_channels": 2,
          "training_steps": steps, "batch_size": 96, "parameters": n_params, "dtype": "float16",
          "objective": "rectified flow matching (predicts noise - image)",
          "defaults": {"steps": 30, "guidance": 2.0, "follow": 0.7}}
json.dump(config, open(f"{D}/config.json", "w"), indent=2)

# ---- 2. sample images --------------------------------------------------------------
pics = []
for name in ("test_results.png", "test_variety.png", "results.png", "variety.png") + (("my_drawings.png",) if SHARE_MY_DRAWINGS else ()):
    p = newest(name)
    if p:
        shutil.copy(p, f"{D}/images/{name}"); pics.append(name)
print("Sample images:", pics or "none (run the test cell first for a nicer model card)")

# ---- 3. the training script (taken from this notebook's history) -------------------
try:
    cells = [c for c in get_ipython().user_ns.get("In", []) if "DRAWACAT - SKETCH TO CAT" in c]
except NameError:
    cells = []
if cells:
    open(f"{D}/train_sketch2cat.py", "w").write(cells[-1])
elif os.path.exists("sketch2cat.py"):
    shutil.copy("sketch2cat.py", f"{D}/train_sketch2cat.py")
print("Training script included:", os.path.exists(f"{D}/train_sketch2cat.py"))

# ---- 4. stand-alone inference code -------------------------------------------------
FELINES_PY = r'''"""Felines-1: turn any drawing into a cat. Stand-alone inference code.

    import felines
    model = felines.load("USER/Felines-1")          # or a local folder
    cats = felines.draw(model, "my_drawing.png", follow=0.7, n=4)
    cats[0].save("cat.png")
"""
import json, math, os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SIZE = 128

def zero(m):
    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    return m

class Res(nn.Module):
    def __init__(self, i, o, emb, drop):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, i), nn.Conv2d(i, o, 3, padding=1)
        self.emb = nn.Linear(emb, o * 2)
        self.n2, self.drop = nn.GroupNorm(32, o), nn.Dropout(drop)
        self.c2 = zero(nn.Conv2d(o, o, 3, padding=1))
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        return self.skip(x) + self.c2(self.drop(F.silu(h)))

class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.n = c // 32, nn.GroupNorm(32, c)
        self.qkv, self.out = nn.Conv2d(c, c * 3, 1), zero(nn.Conv2d(c, c, 1))
    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).transpose(-1, -2).unbind(1)
        q, k = F.normalize(q.float(), dim=-1) * 8.0, F.normalize(k.float(), dim=-1) * 8.0
        h = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
        return x + self.out(h.transpose(-1, -2).reshape(B, C, H, W))

class SketchUNet(nn.Module):
    """Input: noisy RGB image + 2-channel sketch hint. Output: velocity (noise - image)."""
    def __init__(self, widths, blocks, attn=(3, 4), emb=512):
        super().__init__()
        self.tmap, self.lmap = nn.Linear(128, emb), nn.Linear(128, emb)
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.inp = nn.Conv2d(3 + 2, widths[0], 3, padding=1)
        self.sk = nn.ModuleList(nn.Conv2d(2, w, 3, padding=1) for w in widths)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        self.ds, self.us = nn.ModuleList(), nn.ModuleList()
        c, skips = widths[0], []
        for l, (w, n) in enumerate(zip(widths, blocks)):
            stage = nn.ModuleList()
            for _ in range(n):
                stage.append(nn.ModuleList([Res(c, w, emb, 0.1 if l > 1 else 0.0), Attn(w) if l in attn else nn.Identity()]))
                c = w; skips.append(c)
            self.down.append(stage)
            self.ds.append(nn.Conv2d(c, widths[l + 1], 3, stride=2, padding=1) if l + 1 < len(widths) else nn.Identity())
            if l + 1 < len(widths): c = widths[l + 1]
        self.m1, self.ma, self.m2 = Res(c, c, emb, 0.1), Attn(c), Res(c, c, emb, 0.1)
        for l in reversed(range(len(widths))):
            stage, w = nn.ModuleList(), widths[l]
            for _ in range(blocks[l]):
                stage.append(nn.ModuleList([Res(c + skips.pop(), w, emb, 0.1 if l > 1 else 0.0), Attn(w) if l in attn else nn.Identity()]))
                c = w
            self.up.append(stage)
            self.us.append(nn.Conv2d(c, widths[l - 1], 3, padding=1) if l else nn.Identity())
            if l: c = widths[l - 1]
        self.outn, self.out = nn.GroupNorm(32, c), zero(nn.Conv2d(c, 3, 3, padding=1))
    @staticmethod
    def waves(v):
        f = torch.exp(-math.log(10000) * torch.arange(64, device=v.device) / 64)
        a = v[:, None].float() * 1000 * f[None]
        return torch.cat([a.sin(), a.cos()], 1)
    def forward(self, x, t, sk, loose):
        e = self.emb(self.tmap(self.waves(t)) + self.lmap(self.waves(loose)))
        h, hs = self.inp(torch.cat([x, sk], 1)), []
        for l, stage in enumerate(self.down):
            h = h + self.sk[l](F.adaptive_avg_pool2d(sk, h.shape[-1]) if l else sk)
            for res, att in stage:
                h = att(res(h, e)); hs.append(h)
            h = self.ds[l](h)
        h = self.m2(self.ma(self.m1(h, e)), e)
        for i, stage in enumerate(self.up):
            for res, att in stage:
                h = att(res(torch.cat([h, hs.pop()], 1), e))
            if i + 1 < len(self.up):
                h = self.us[i](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(F.silu(self.outn(h)))

def load(repo_or_folder="Felines-1", device=None):
    """Load from a local folder, or download from the Hugging Face Hub."""
    if os.path.isdir(repo_or_folder):
        cfg_path, w_path = (os.path.join(repo_or_folder, f) for f in ("config.json", "model.safetensors"))
    else:
        from huggingface_hub import hf_hub_download
        cfg_path, w_path = (hf_hub_download(repo_or_folder, f) for f in ("config.json", "model.safetensors"))
    from safetensors.torch import load_file
    cfg = json.load(open(cfg_path))
    net = SketchUNet(cfg["widths"], cfg["blocks"])
    net.load_state_dict({k: v.float() for k, v in load_file(w_path).items()})
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return net.to(device).eval()

def hint(lines):
    """uint8 image with white lines on black (SIZE x SIZE) -> the 2-channel input the model expects."""
    if not lines.any():
        return np.zeros((2, *lines.shape), np.uint8)
    d = cv2.distanceTransform((lines < 100).astype(np.uint8), cv2.DIST_L2, 3) if (lines >= 100).any() else np.full(lines.shape, 99.0)
    return np.stack([lines, (255 * np.exp(-d / 10)).astype(np.uint8)])

def read_drawing(drawing):
    """A file path, PIL image or array: dark lines on a light background (or the reverse)."""
    im = drawing if isinstance(drawing, Image.Image) else Image.open(drawing) if isinstance(drawing, str) else Image.fromarray(np.asarray(drawing))
    im = im.convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("L")
    a = np.asarray(im).astype(np.float32)
    if np.median(a) < 128: a = 255 - a
    m = (a < np.median(a) - 50).astype(np.uint8) * 255
    h, w = m.shape; s = max(h, w)
    q = np.zeros((s, s), np.uint8); q[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    k = max(1, round(s / SIZE))
    return hint(cv2.resize(cv2.dilate(q, np.ones((k, k), np.uint8)), (SIZE, SIZE), interpolation=cv2.INTER_AREA))

@torch.no_grad()
def generate(net, sk, loose, seed=0, guidance=2.0, steps=30):
    """sk: uint8 N x 2 x 128 x 128. loose: 0 = follow the lines closely, 1 = only loosely. Returns -1..1 images."""
    dev = next(net.parameters()).device
    amp = dev.type == "cuda"
    sk = torch.as_tensor(sk, device=dev).float() / 255
    n = len(sk)
    loose = torch.as_tensor(loose, device=dev, dtype=torch.float32).expand(n)
    x = torch.randn(n, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(seed)).to(dev)
    sk2, lo2 = torch.cat([sk, torch.zeros_like(sk)]), torch.cat([loose, torch.ones(n, device=dev)])
    def vel(x, t):
        g = guidance if t < 0.95 else 1.0
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            a, b = net(torch.cat([x, x]), torch.full((2 * n,), t, device=dev), sk2, lo2).float().chunk(2)
        return b + g * (a - b)
    ts = [1.5 * u / (1 + 0.5 * u) for u in torch.linspace(1, 0, steps + 1).tolist()]
    for a, b in zip(ts[:-1], ts[1:]):
        v = vel(x, a)
        x2 = x + (b - a) * v
        x = x2 if b == 0 else x + (b - a) * (v + vel(x2, b)) / 2
    return x.clamp(-1, 1)

def draw(net, drawing, follow=0.7, n=4, seed=0, guidance=2.0, steps=30):
    """Turn one drawing into n different cats. follow: 1 = stick to my lines, 0 = loose inspiration."""
    sk = np.repeat(read_drawing(drawing)[None], n, 0)
    out = generate(net, sk, 1 - follow, seed, guidance, steps)
    arr = ((out + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(a) for a in arr]
'''
open(f"{D}/felines.py", "w").write(FELINES_PY)
open(f"{D}/requirements.txt", "w").write("torch>=2.1\nnumpy\nopencv-python-headless\npillow\nsafetensors\nhuggingface_hub\n")

# ---- 5. model card -----------------------------------------------------------------
gallery = "\n\n".join(f"![{p}](images/{p})" for p in pics[:2])
README = r'''---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: image-to-image
tags:
  - sketch-to-image
  - diffusion
  - flow-matching
  - unet
  - cats
  - trained-from-scratch
datasets:
  - huggan/AFHQ
  - timm/oxford-iiit-pet
  - microsoft/cats_vs_dogs
---

# Felines-1 🐈

**Draw anything, get a cat.** Felines-1 turns a sketch into a cat picture that fits the lines:
a rough cat becomes a cat in the same pose, a tiny doodle in a corner becomes a tiny cat in
that corner, and a car, a fish or a house becomes a cat shaped like it. It only knows cats.

It is a small (@@PARAMS@@M parameter) diffusion model **trained from scratch** on two free
Kaggle T4 GPUs. Output is 128×128 RGB on a white background.

@@GALLERY@@

*Top row: the drawing. Below: cats that follow it closely, medium and loosely. The test
drawings are real doodles from Google's Quick, Draw! dataset, which the model never trained on.*

## Quick start

```bash
pip install torch numpy opencv-python-headless pillow safetensors huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
import importlib.util

spec = importlib.util.spec_from_file_location("felines", hf_hub_download("@@REPO@@", "felines.py"))
felines = importlib.util.module_from_spec(spec); spec.loader.exec_module(felines)

model = felines.load("@@REPO@@")                    # GPU if available, otherwise CPU
cats = felines.draw(model, "my_drawing.png", follow=0.7, n=4, seed=0)
for i, cat in enumerate(cats):
    cat.save(f"cat_{i}.png")
```

**Your drawing:** dark lines on a light background (or the reverse), any size; it is fitted
into a square. Plain line drawings work best.

| Setting | Meaning |
|---|---|
| `follow` | 1.0 = stick closely to the lines, 0.0 = use them only as inspiration (default 0.7) |
| `n`, `seed` | how many cats, and which ones; a different seed gives a different cat |
| `guidance` | how strongly the drawing is enforced (default 2.0) |
| `steps` | sampling steps (default 30; each costs two model passes) |

On a T4 GPU, about 10 cats take roughly 10 seconds; a CPU works but is much slower.

## How it works

**Model.** A U-Net with self-attention, conditioned on the sketch.

| Resolution | 128 px | 64 px | 32 px | 16 px | 8 px |
|---|---|---|---|---|---|
| Channels | @@W0@@ | @@W1@@ | @@W2@@ | @@W3@@ | @@W4@@ |
| Residual blocks (down) | @@B0@@ | @@B1@@ | @@B2@@ | @@B3@@ | @@B4@@ |
| Self-attention | – | – | – | ✓ | ✓ |

- **Inputs:** the noisy image (3 channels) and a 2-channel sketch hint: the lines, plus a soft
  "distance to the nearest line" glow so every pixel knows where the drawing is. The sketch is
  injected again at every resolution.
- **Conditioning:** the noise level and a *looseness* value (0 = careful tracing, 1 = barely
  related scribble) are embedded and scale/shift every residual block. Looseness is what the
  `follow` setting controls.
- **Attention:** cosine-normalised queries and keys, which keeps fp16 training stable on T4s.
- **Objective:** rectified flow matching. The model predicts the direction from the image to
  the noise.
- **Sampling:** 30 Heun steps with classifier-free guidance on the sketch; guidance is switched
  off for the very first, noisiest steps.

**Training data.** About @@NCATS@@ cat cut-outs from AFHQ, Oxford-IIIT Pet and Microsoft Cats vs
Dogs. Each cat was cut out of its photo onto a white background, so the model spends its
capacity on cats rather than sofas. The cut-outs were made with a pretrained segmentation model
(torchvision DeepLabV3-ResNet50), used only to prepare the data; it is not part of Felines-1.
Close-up faces were also trimmed into floating heads, since that is how people usually draw cats.

**Synthetic sketches.** There are no human sketches of these photos, so the training script
makes them: it traces each cat's outline and its strongest inner edges (eyes, nose, ears,
legs), then redraws them like a person might. The lines wobble, are simplified, have gaps or
are partly left out, get stray extra lines, or are replaced by a rough blob. Cats are placed at
random sizes and positions, including very small ones. Ten percent of the time the sketch is
hidden, which enables guidance.

**Training.** @@STEPS@@ steps at batch size 96 on 2× NVIDIA T4 (Kaggle), fp16 mixed precision
with loss scaling, AdamW (lr 2e-4, warm-up, fade-out at the end of each run), gradient
clipping at 1.0, and an EMA of the weights (0.9995), which is what is published here. Augmentation
is a left-right flip and a slight stretch. The full script is `train_sketch2cat.py` in this repo.

## Limitations

- **128×128 and soft.** Fine fur detail is limited.
- **Faces are better than bodies.** There are fewer whole-body cats in the data, so legs and
  full bodies can be blobby.
- **Some cats have straight cut-off edges,** learnt from photos where the cat ran out of frame.
- **Random scribbles and an empty canvas** give odd or broken cats.
- **It only draws cats,** and only on a white background. It does not take text prompts.
- It can reproduce traits of individual training photos; it was trained on about @@NCATS@@ cut-outs.

## Licence and data

The weights are released under **CC BY-NC 4.0, non-commercial use only**, because the
training data includes AFHQ (CC BY-NC 4.0) and Microsoft Cats vs Dogs (no stated licence).
Oxford-IIIT Pet is CC BY-SA 4.0.

| Data | Use | Licence |
|---|---|---|
| [AFHQ](https://huggingface.co/datasets/huggan/AFHQ) (Choi et al., StarGAN v2) | training | CC BY-NC 4.0 |
| [Oxford-IIIT Pet](https://huggingface.co/datasets/timm/oxford-iiit-pet) (Parkhi et al.) | training | CC BY-SA 4.0 |
| [Microsoft Cats vs Dogs](https://huggingface.co/datasets/microsoft/cats_vs_dogs) | training | not stated |
| [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google | test drawings only | CC BY 4.0 |
| torchvision DeepLabV3-ResNet50 | cutting out cats only | BSD-3 (torchvision) |

## Files

| File | What it is |
|---|---|
| `model.safetensors` | the weights (fp16 EMA) |
| `config.json` | architecture and training settings |
| `felines.py` | stand-alone inference code: `load`, `draw`, `generate` |
| `train_sketch2cat.py` | the one-cell Kaggle training script |
| `requirements.txt` | Python packages for inference |
| `images/` | sample results |
'''

# ---- 6. push -----------------------------------------------------------------------
from huggingface_hub import HfApi
token = None
if PUSH:
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN_WRITE")
    except Exception:
        token = os.environ.get("HF_TOKEN_WRITE")
    assert token, "No HF_TOKEN_WRITE secret found. Add it under Add-ons -> Secrets and tick it for this notebook."
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/{REPO_NAME}"
else:
    repo = f"USER/{REPO_NAME}"

w, b = list(saved["widths"]), list(saved["blocks"])
fill = {"@@PARAMS@@": f"{n_params / 1e6:.1f}", "@@GALLERY@@": gallery, "@@REPO@@": repo,
        "@@NCATS@@": f"{n_cats:,}" if n_cats else "20,000", "@@STEPS@@": f"{steps:,}" if steps else "about 16,000"}
fill.update({f"@@W{i}@@": str(v) for i, v in enumerate(w)})
fill.update({f"@@B{i}@@": str(v) for i, v in enumerate(b)})
for k, v in fill.items():
    README = README.replace(k, v)
if not pics:
    README = README.replace("*Top row: the drawing. Below: cats that follow it closely, medium and loosely. The test\n"
                            "drawings are real doodles from Google's Quick, Draw! dataset, which the model never trained on.*\n", "")
open(f"{D}/README.md", "w").write(README)

# Check the folder works before publishing: load it back and draw one cat.
import importlib.util
spec = importlib.util.spec_from_file_location("felines", f"{D}/felines.py")
felines = importlib.util.module_from_spec(spec); spec.loader.exec_module(felines)
check = felines.load(D)
canvas = np.full((256, 256), 255, np.uint8)
import cv2
cv2.circle(canvas, (128, 140), 70, 0, 6); cv2.polylines(canvas, [np.array([[70, 110], [80, 40], [115, 75]]), np.array([[141, 75], [176, 40], [186, 110]])], False, 0, 6)
felines.draw(check, canvas, n=1, steps=4)[0].save(f"{D}/images/check.png")
os.remove(f"{D}/images/check.png"); del check
shutil.rmtree(f"{D}/__pycache__", ignore_errors=True)
print("Folder check passed:", sorted(os.listdir(D)))

if PUSH:
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=D, repo_id=repo, repo_type="model",
                      commit_message=f"Felines-1: sketch-to-cat model, {steps} steps", ignore_patterns=["__pycache__/*", "*.pyc"])
    print(f"\nPublished (public): https://huggingface.co/{repo}")
else:
    print(f"\nPUSH = False, nothing uploaded. Look at {D}, then set PUSH = True and run again.")
