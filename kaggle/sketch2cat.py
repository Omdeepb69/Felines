# ============================================================================
# DRAWACAT - SKETCH TO CAT: any drawing in, a cat photo that fits it out
# Paste this whole file into ONE Kaggle cell and run it.
#
# Kaggle settings (right sidebar):  Accelerator = GPU T4 x2,  Internet = On
#
# The generator is trained from scratch. A pretrained segmentation model is used
# once, only to cut the cats out of their photos while preparing the data.
# It is ordinary ML training: no installs, tunnels, web servers, logins,
# background services or keep-alive tricks, and it stops by itself.
#
# Data (personal, non-commercial use): AFHQ (CC BY-NC 4.0), Oxford-IIIT Pet
# (CC BY-SA 4.0), Microsoft Cats vs Dogs (licence not stated), and a few
# Quick, Draw! doodles by Google (CC BY 4.0) for testing.
# ============================================================================
import copy, glob, io, json, math, multiprocessing as mp, os, shutil, sys, time, urllib.request
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# ------------------------------- settings -----------------------------------
MAX_HOURS = 8.0      # training time, after preparing the photos (first run only, roughly 15-60 min).
                     # Keep at 10 or below. Set 0 to only turn drawings in a "my-drawings" input into cats.
BATCH     = 96       # total across both GPUs; lower to 64 if out of memory
LR        = 2e-4
SAVE_MIN  = 20       # minutes between checkpoints and previews
STEPS     = 30       # sampling steps
GUIDANCE  = 2.0      # how strongly the sketch is enforced when drawing
WIDTHS    = (64, 128, 256, 384, 384)   # channels at 128, 64, 32, 16 and 8 px
BLOCKS    = (1, 2, 2, 2, 2)
SIZE, STORE, WORK = 128, 160, 384      # output, stored cat and preparation sizes
SEED      = 0

SMOKE = os.environ.get("DRAWACAT_SMOKE") == "1"   # tiny CPU test, not for real use
LIMIT = None
if SMOKE:
    MAX_HOURS, BATCH, SAVE_MIN, STEPS = float(os.environ.get("SMOKE_HOURS", 0.01)), 8, 1, 4
    WIDTHS, BLOCKS, LIMIT = (32, 32, 64, 96, 128), (1, 1, 1, 1, 1), int(os.environ.get("SMOKE_LIMIT", 40))

KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else "./out"
TMP = "/tmp/drawacat" if KAGGLE else os.environ.get("DRAWACAT_DATA", "./data")
INPUT = "/kaggle/input" if KAGGLE else "./input"
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
CKPT, MODEL, CACHE = f"{OUT}/sketch2cat_checkpoint.pt", f"{OUT}/sketch2cat_model.pt", f"{OUT}/cats_prepared.npz"

if not torch.cuda.is_available() and not SMOKE:
    raise RuntimeError("No GPU found. Set Accelerator to 'GPU T4 x2' in the sidebar, then run again.")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPU, AMP = torch.cuda.device_count(), dev.type == "cuda"
CPUS = 2 if SMOKE else max(2, os.cpu_count() or 2)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
cv2.setNumThreads(0)
# Background runs write the bar to a log file, so refresh it less often there.
BATCH_RUN = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch"
def bar(*a, **k):
    return tqdm(*a, file=sys.stdout, dynamic_ncols=False, ncols=110, mininterval=30 if BATCH_RUN else 1, **k)
print("PyTorch", torch.__version__, "|", [torch.cuda.get_device_name(i) for i in range(N_GPU)] or "CPU")

# ============================ 1. PHOTOS -> CATS =============================
HF = "https://huggingface.co/api/datasets/"
SOURCES = [   # file, address, label column, is it a close-up face set?
    ("afhq1", HF + "huggan/AFHQ/parquet/default/train/1.parquet", "label", True),   # file 0 holds no cats
    ("pets0", HF + "timm/oxford-iiit-pet/parquet/default/train/0.parquet", "label_cat_dog", False),
    ("pets1", HF + "timm/oxford-iiit-pet/parquet/default/test/0.parquet", "label_cat_dog", False),
    ("cvd0", HF + "microsoft/cats_vs_dogs/parquet/default/train/0.parquet", "labels", False),   # file 1 has only 36 cats
]   # the cat label is 0 in all of them

def download(url, path):
    if os.path.exists(path):
        return path
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(path + ".part", "wb") as f:
                size = int(r.headers.get("Content-Length") or 0)
                with bar(total=size or None, unit="B", unit_scale=True, desc="Download " + os.path.basename(path)) as b:
                    while chunk := r.read(1 << 20):
                        f.write(chunk); b.update(len(chunk))
            if size and os.path.getsize(path + ".part") != size:
                raise OSError("incomplete download")
            os.replace(path + ".part", path)
            return path
        except OSError as e:
            err = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}. Is Internet switched on in the sidebar?") from err

def letterbox(raw):
    """Decode a photo and fit it inside a WORK x WORK square. Returns pixels and the used (h, w)."""
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None   # a few files in these sets are damaged
    w, h = im.size
    if min(w, h) < 100:
        return None
    s = WORK / max(w, h)
    w, h = max(1, round(w * s)), max(1, round(h * s))
    out = np.full((WORK, WORK, 3), 120, np.uint8)
    out[:h, :w] = np.asarray(im.resize((w, h), Image.LANCZOS if s < 1 else Image.BICUBIC))
    return out, h, w

def refine(img, p):
    """Guided filter: makes the soft cat mask follow the fur edge in the photo."""
    g, r, eps = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (13, 13), 1e-3
    mg, mp_ = cv2.blur(g, r), cv2.blur(p, r)
    a = (cv2.blur(g * p, r) - mg * mp_) / (cv2.blur(g * g, r) - mg * mg + eps)
    return np.clip(cv2.blur(a, r) * g + cv2.blur(mp_ - a * mg, r), 0, 1)

def trace(edge):
    """Turn a thin edge image into pen strokes by walking along connected pixels."""
    left = set(zip(*np.nonzero(edge)[::-1]))
    nb = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    ends = [p for p in left if sum((p[0] + dx, p[1] + dy) in left for dx, dy in nb) == 1]
    strokes = []
    while left:
        p = ends.pop() if ends else next(iter(left))
        if p not in left:
            continue
        left.discard(p); path = [p]
        while True:
            for dx, dy in nb:
                q = (p[0] + dx, p[1] + dy)
                if q in left:
                    left.discard(q); path.append(q); p = q
                    break
            else:
                break
        strokes.append(np.array(path, np.float32))
    return strokes

def smooth(p, closed):
    k = np.array([1, 4, 6, 4, 1], np.float32) / 16
    if len(p) < 8:
        return p
    q = np.concatenate([p[-2:], p, p[:2]]) if closed else np.concatenate([p[:1], p[:1], p, p[-1:], p[-1:]])
    return np.stack([np.convolve(q[:, i], k, "valid") for i in (0, 1)], 1)

def cut_out(job):
    """One photo + cat mask -> (RGBA cat, touched sides, outline strokes, detail strokes), or None if unusable."""
    img, h, w, prob, face, head_only = job
    img, p = img[:h, :w], prob[:h, :w].astype(np.float32) / 255
    if head_only:   # trim the neck of a close-up to a rounded chin, like the floating heads people doodle
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx / w - 0.5) / 0.47, (yy / h - 0.50) / 0.46
        p = p * ((v < 0) | (u * u + v * v < 1))
    _, lab, stats, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8))
    if len(stats) < 2:
        return None
    k = 1 + int(stats[1:, 4].argmax())
    x, y, bw, bh, area = stats[k]
    if area < 0.05 * h * w or area < 0.8 * stats[1:, 4].sum() or min(bw, bh) < 60 or area < 0.25 * bw * bh:
        return None
    if ((p > 0.2) & (p < 0.8)).sum() > 0.35 * area:   # the segmenter was unsure about this one
        return None
    near = cv2.dilate((lab == k).astype(np.uint8), np.ones((7, 7), np.uint8))
    a = p * near if head_only else refine(img, p) * near
    a = np.clip((a - 0.25) / 0.6, 0, 1)
    touch = [x <= 2, y <= 2, x + bw >= w - 2, y + bh >= h - 2]   # left, top, right, bottom
    if head_only:
        touch[3] = False
    L = max(bw, bh)
    img, a = img[y:y + bh, x:x + bw], a[y:y + bh, x:x + bw]

    # outline
    S = 256 / L
    sz = (max(8, round(bw * S)), max(8, round(bh * S)))
    m = cv2.resize(a, sz, interpolation=cv2.INTER_LINEAR)
    solid = cv2.GaussianBlur(m, (0, 0), 2.5) > 0.5
    pad = cv2.copyMakeBorder(solid.astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    cs = cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
    outline = []
    for c in cs:
        if len(c) < 60:
            continue
        c = smooth(c[:, 0].astype(np.float32) - 2, True)
        off = ((touch[0] & (c[:, 0] < 3)) | (touch[1] & (c[:, 1] < 3)) |
               (touch[2] & (c[:, 0] > sz[0] - 4)) | (touch[3] & (c[:, 1] > sz[1] - 4)))
        if off.any():   # the cat runs out of the photo here, so there is no real outline to draw
            c, off = np.roll(c, -int(off.argmax()), 0), np.roll(off, -int(off.argmax()))
            cuts = np.flatnonzero(np.diff(off.astype(int))) + 1
            outline += [s for s, o in zip(np.split(c, cuts), np.split(off, cuts)) if not o[0] and len(s) > 8]
        else:
            outline.append(np.concatenate([c, c[:1]]))
    if not outline:
        return None

    # eyes, nose, legs, ears: the strongest edges inside the cat
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), sz, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.bilateralFilter(g, 9, 40, 7), (0, 0), 1.6)
    inner = cv2.erode(solid.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    if inner.sum() < 500:
        return None
    hi = max(25.0, float(np.percentile(mag[inner], 93)))
    e = (cv2.Canny(g, hi * 0.45, hi) > 0) & inner
    detail = []
    for s in trace(e):
        if len(s) >= 12:
            i = s.astype(int)
            detail.append((len(s) ** 0.5 * float(mag[i[:, 1], i[:, 0]].mean()), smooth(s, False)))
    detail = [s for _, s in sorted(detail, key=lambda z: -z[0])[:32]]

    thin = lambda s: np.concatenate([s[:-1:3], s[-1:]]) / 256     # units: longest side of the cat = 1
    f = STORE / L
    dw, dh = min(STORE, max(8, round(bw * f))), min(STORE, max(8, round(bh * f)))
    rgba = np.zeros((STORE, STORE, 4), np.uint8)
    how = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    rgba[:dh, :dw, :3] = cv2.resize(img, (dw, dh), interpolation=how)
    rgba[:dh, :dw, 3] = (cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) * 255).round()
    rgba[..., :3][rgba[..., 3] == 0] = 0
    return rgba, (dw, dh), touch, [thin(s) for s in outline], [thin(s) for s in detail], face

def safe_cut(job):
    try:
        return cut_out(job)
    except Exception:      # one odd photo should not stop the whole run
        return None

def photo_batches(path, col, n=32):
    import pyarrow.parquet as pq
    buf, seen = [], 0
    for rb in pq.ParquetFile(path).iter_batches(batch_size=n, columns=["image", col]):
        for im, y in zip(rb["image"], rb[col].to_pylist()):
            if y != 0:
                continue
            r = letterbox(im["bytes"].as_py())
            seen += 1
            if r: buf.append(r)
            if len(buf) == n:
                yield buf; buf = []
            if LIMIT and seen >= LIMIT:
                break
        if LIMIT and seen >= LIMIT:
            break
    if buf: yield buf

def prepare():
    found = [CACHE] if os.path.exists(CACHE) else glob.glob(f"{INPUT}/**/cats_prepared.npz", recursive=True)
    if found:
        print("Using the cats prepared earlier.")
        if found[0] != CACHE: shutil.copy(found[0], CACHE)   # keep it in this run's output for next time
        with np.load(found[0]) as z: return dict(z)
    from torchvision.models.segmentation import deeplabv3_resnet50
    seg = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=21, aux_loss=True)
    seg.load_state_dict(torch.load(download(
        "https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth", f"{TMP}/deeplab.pth"),
        map_location="cpu", weights_only=True))
    seg = seg.to(dev).eval()
    mean, std = (torch.tensor(v, device=dev)[None, :, None, None] for v in ((.485, .456, .406), (.229, .224, .225)))
    cats, total = [], 0
    with mp.get_context("fork").Pool(CPUS) as pool:
        for name, url, col, face in SOURCES:
            if SMOKE and not os.path.exists(f"{TMP}/{name}.parquet"):
                continue
            path, kept, pending = download(url, f"{TMP}/{name}.parquet"), 0, []
            def collect(res):
                for r in res.get():
                    if r is not None: cats.append(r)
            with bar(desc=f"Cutting out cats ({name})", unit=" photos") as b:
                for batch in photo_batches(path, col):
                    x = torch.from_numpy(np.stack([i[0] for i in batch])).to(dev).permute(0, 3, 1, 2).float() / 255
                    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=AMP):
                        pr = seg((x - mean) / std)["out"].float().softmax(1)[:, 8]      # class 8 = cat
                    pr = (pr * 255).round().byte().cpu().numpy()
                    jobs = [(i, h, w, p, face, False) for (i, h, w), p in zip(batch, pr)]
                    if face: jobs += [(i, h, w, p, face, True) for (i, h, w), p in zip(batch, pr)]
                    pending.append(pool.map_async(safe_cut, jobs, chunksize=4))
                    if len(pending) > 4: collect(pending.pop(0))
                    total += len(batch); b.update(len(batch))
                for p in pending: collect(p)
            if not SMOKE: os.remove(path)
    del seg
    if AMP: torch.cuda.empty_cache()
    if len(cats) < (10 if SMOKE else 3000):
        raise RuntimeError(f"Only {len(cats)} usable cats were found, so something went wrong while preparing the photos.")
    # Pack everything into flat arrays, which the loader processes can share cheaply.
    pts, s_len, s_kind, c_off = [], [], [], [0]
    for c in cats:
        for kind, group in ((0, c[3]), (1, c[4])):
            for s in group:
                pts.append(s.astype(np.float32)); s_len.append(len(s)); s_kind.append(kind)
        c_off.append(len(s_len))
    d = dict(rgba=np.stack([c[0] for c in cats]), wh=np.array([c[1] for c in cats]), touch=np.array([c[2] for c in cats]),
             face=np.array([c[5] for c in cats]), pts=np.concatenate(pts), s_off=np.concatenate([[0], np.cumsum(s_len)]),
             s_kind=np.array(s_kind), c_off=np.array(c_off))
    print(f"{len(cats):,} clean cat cut-outs from {total:,} photos. Saving them...")
    np.savez_compressed(CACHE + ".tmp.npz", **d); os.replace(CACHE + ".tmp.npz", CACHE)
    return d

# ========================= 2. CATS -> MESSY SKETCHES ========================
def ink(strokes, width, size=SIZE):
    im = np.zeros((size, size), np.uint8)
    for s in strokes:
        if len(s):
            q = np.round(s * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(im, [q if len(q) > 1 else np.repeat(q, 2, 0)], False, 255, width, cv2.LINE_AA, 4)
    return im

def hint(im):
    """Two channels: the lines, and a soft glow that tells every pixel how near a line is."""
    if not im.any():
        return np.zeros((2, *im.shape), np.uint8)
    d = cv2.distanceTransform((im < 100).astype(np.uint8), cv2.DIST_L2, 3) if (im >= 100).any() else np.full(im.shape, 99.0)
    return np.stack([im, (255 * np.exp(-d / 10)).astype(np.uint8)])

def roughen(outline, detail, L, loose, r):
    """Redraw clean strokes like a person would. loose: 0 = careful tracing, 1 = barely related scribble."""
    keep = r.random() ** 0.7                        # some people draw only the outline, some add every detail
    detail = [s for i, s in enumerate(detail) if r.random() < keep * (1.15 - i / max(1, len(detail)))]
    if loose > 0.5 and outline and r.random() < 0.3:       # simple blob instead of a true outline
        big = max(outline, key=len)
        if len(big) >= 5:
            outline = [cv2.convexHull(big.astype(np.float32))[:, 0]]
            outline[0] = np.concatenate([outline[0], outline[0][:1]])
    parts = []
    for s in outline:                                                  # leave gaps in the outline
        n = int(r.integers(1, 7))
        parts += [c for c in np.array_split(s, n) if len(c) > 1 and r.random() > 0.3 * loose] if len(s) > 12 else [s]
    strokes = parts + detail
    if loose > 0.75 and len(strokes) > 3 and r.random() < 0.35:        # only a few stray lines survive
        strokes = [strokes[i] for i in r.choice(len(strokes), int(r.integers(1, 4)), replace=False)]
    amp, fr, ph = 0.075 * L * loose, r.uniform(0.5, 2.0, (2, 2)) * 2 * np.pi / max(L, 1), r.uniform(0, 6.28, (2, 2))
    out = []
    for s in strokes:
        s = s + amp * np.stack([np.sin(s @ fr[0] + ph[0, 0]) + 0.4 * np.sin(2.3 * (s @ fr[0][::-1]) + ph[0, 1]),
                                np.sin(s @ fr[1] + ph[1, 0]) + 0.4 * np.sin(2.3 * (s @ fr[1][::-1]) + ph[1, 1])], 1)
        c = s.mean(0)
        s = (s - c) * (1 + 0.2 * loose * r.normal()) + c + r.normal(0, 0.02 * L * loose, 2)
        eps = L * (0.004 + 0.03 * loose * r.random())
        out.append(cv2.approxPolyDP(s.astype(np.float32).reshape(-1, 1, 2), eps, False)[:, 0])
    for _ in range(r.poisson(2.5 * loose)):                             # extra lines that mean nothing
        a, b = r.uniform(0, SIZE, 2), r.normal(0, SIZE * 0.25, 2)
        t = np.linspace(0, 1, 12)[:, None]
        out.append((a + b * t + r.normal(0, SIZE * 0.12, 2) * t * (1 - t) * 4).astype(np.float32))
    return out

def example(d, i, r, loose=None):
    """One training pair: a cat placed somewhere on a white canvas, and a messy sketch of it."""
    (w, h), (l, t, rr, b) = d["wh"][i], d["touch"][i]
    L0 = max(w, h)
    if (l and rr) or (t and b):                                   # fills the photo: must also fill the canvas
        need = max(SIZE / w if l and rr else 0, SIZE / h if t and b else 0)
        L = L0 * need * r.uniform(1.0, 1.12)
    else:
        L = SIZE * (r.uniform(0.18, 0.5) if r.random() < 0.25 else r.uniform(0.5, 0.97))
    st = math.exp(r.normal(0, 0.06))
    nw, nh = max(6, round(w * L / L0 * st)), max(6, round(h * L / L0 / st))
    def place(n, lo, hi):
        free = SIZE - n
        if lo and hi: return round(free / 2 + r.uniform(-.5, .5) * max(0, -free))
        if lo: return 0
        if hi: return free
        return int(r.integers(min(0, free), max(0, free) + 1))
    x, y = place(nw, l, rr), place(nh, t, b)
    src = d["rgba"][i][:h, :w].astype(np.float32) / 255
    src[..., :3] *= src[..., 3:]                                                 # avoids coloured fringes
    c = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA if nw < w else cv2.INTER_LINEAR)
    img = np.ones((SIZE, SIZE, 3), np.float32)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(SIZE, x + nw), min(SIZE, y + nh)
    c = c[y0 - y:y1 - y, x0 - x:x1 - x]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - c[..., 3:]) + c[..., :3]
    k = np.array([nw * L0 / w, nh * L0 / h], np.float32)
    groups = ([], [])
    for j in range(d["c_off"][i], d["c_off"][i + 1]):
        groups[d["s_kind"][j]].append(d["pts"][d["s_off"][j]:d["s_off"][j + 1]] * k + (x, y))
    loose = float(r.random()) if loose is None else loose
    pen = 1 if max(nw, nh) < 45 else int(r.choice([1, 2, 3], p=[0.45, 0.45, 0.1]))
    sk = hint(ink(roughen(*groups, max(nw, nh), loose, r), pen))
    img = (img.clip(0, 1) * 255).round().astype(np.uint8).transpose(2, 0, 1)
    if r.random() < 0.5:
        img, sk = img[..., ::-1], sk[..., ::-1]
    return img.copy(), sk.copy(), loose

class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, d, ids, seed):
        self.d, self.ids, self.seed = d, ids, seed
    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        cv2.setNumThreads(0)
        r = np.random.default_rng([self.seed, w.id if w else 0])
        while True:
            e = [example(self.d, i, r) for i in r.choice(self.ids, BATCH)]
            yield (torch.from_numpy(np.stack([q[0] for q in e])), torch.from_numpy(np.stack([q[1] for q in e])),
                   torch.tensor([q[2] for q in e], dtype=torch.float32))

# ================================ 3. MODEL ==================================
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
        q, k = F.normalize(q.float(), dim=-1) * 8.0, F.normalize(k.float(), dim=-1) * 8.0   # keeps fp16 from overflowing
        h = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
        return x + self.out(h.transpose(-1, -2).reshape(B, C, H, W))

class SketchUNet(nn.Module):
    """Input: noisy RGB image + sketch. Output: direction from cat to noise."""
    def __init__(self, widths, blocks, attn=(3, 4), emb=512):
        super().__init__()
        self.tmap, self.lmap = nn.Linear(128, emb), nn.Linear(128, emb)
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.inp = nn.Conv2d(3 + 2, widths[0], 3, padding=1)
        self.sk = nn.ModuleList(nn.Conv2d(2, w, 3, padding=1) for w in widths)   # re-shows the sketch at every size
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

class FlowLoss(nn.Module):
    """Flow matching: blend cat and noise, then predict the direction (noise - cat)."""
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x, noise, t, sk, loose):
        tt = t[:, None, None, None]
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):   # T4 has no native bf16
            v = self.net((1 - tt) * x + tt * noise, t, sk, loose)
        return (v.float() - (noise - x)).square().mean((1, 2, 3))

@torch.no_grad()
def generate(net, sk, loose, seed=0, guidance=GUIDANCE, steps=STEPS):
    """sk: uint8 hints, N x 2 x 128 x 128. Returns images in -1..1. Same seed = same kind of cat."""
    net.eval()
    sk = torch.as_tensor(sk, device=dev).float() / 255
    n = len(sk)
    loose = torch.as_tensor(loose, device=dev, dtype=torch.float32).expand(n)
    x = torch.randn(n, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(seed)).to(dev)
    sk2, lo2 = torch.cat([sk, torch.zeros_like(sk)]), torch.cat([loose, torch.ones(n, device=dev)])
    def vel(x, t):
        g = guidance if t < 0.95 else 1.0
        with torch.autocast(dev.type, dtype=torch.float16, enabled=AMP):
            a, b = net(torch.cat([x, x]), torch.full((2 * n,), t, device=dev), sk2, lo2).float().chunk(2)
        return b + g * (a - b)
    ts = [1.5 * u / (1 + 0.5 * u) for u in torch.linspace(1, 0, steps + 1).tolist()]   # more steps where shape forms
    for a, b in zip(ts[:-1], ts[1:]):
        v = vel(x, a)
        x2 = x + (b - a) * v
        x = x2 if b == 0 else x + (b - a) * (v + vel(x2, b)) / 2
    return x.clamp(-1, 1)

# ============================ 4. TEST DRAWINGS ==============================
def fit(strokes, size, cx=0.5, cy=0.5):
    p = np.concatenate(strokes); lo, hi = p.min(0), p.max(0)
    k = size * SIZE / max(1, (hi - lo).max())
    return [(s - (lo + hi) / 2) * k + np.array([cx, cy]) * SIZE for s in strokes]

def doodles(word, n):
    """The first few real human doodles of `word`; reads only the start of the file."""
    out = []
    with urllib.request.urlopen(f"https://storage.googleapis.com/quickdraw_dataset/full/simplified/{word}.ndjson", timeout=60) as f:
        while len(out) < n:
            r = json.loads(f.readline())
            if r["recognized"]:
                out.append([np.array(s, np.float32).T for s in r["drawing"]])
    return out

def test_sketches(d, val):
    r = np.random.default_rng(7)
    sk = [example(d, i, r, 0.1)[1] for i in val[:3]]                    # traced from unseen photos
    try:
        c, car, dog, house = doodles("cat", 4), doodles("car", 1), doodles("dog", 1), doodles("house", 1)
        for s, size, x, y in ((c[0], .8, .5, .5), (c[1], .8, .5, .5), (c[2], .8, .5, .5), (c[3], .25, .25, .75),
                              (car[0], .85, .5, .5), (dog[0], .85, .5, .5), (house[0], .8, .5, .5)):
            sk.append(hint(ink(fit(s, size, x, y), 2)))
    except OSError:
        print("Could not fetch the test doodles; using photo sketches only.")
    t = np.linspace(0, 1, 20)[:, None]
    lines = [r.uniform(15, 113, 2) * (1 - t) + r.uniform(15, 113, 2) * t + r.normal(0, 30, 2) * t * (1 - t) * 4 for _ in range(5)]
    sk.append(hint(ink(lines, 2)))
    return np.stack(sk)

def sheet(rows, path, show=True, scale=1.5):
    """rows: list of N x 3 x 128 x 128 tensors in -1..1, one per row."""
    a = torch.stack([r.cpu().float() for r in rows])
    a = ((a + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 3, 1, 4, 2).numpy()
    im = Image.fromarray(a.reshape(a.shape[0] * SIZE, -1, 3).copy())
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    im.save(path)
    if show:
        try:
            from IPython import get_ipython
            from IPython.display import display
            if get_ipython() is not None: display(im)
        except ImportError:
            pass

def as_paper(sk):
    return (1 - torch.as_tensor(sk)[:, :1].float() / 127.5).expand(-1, 3, -1, -1)

def read_drawing(path):
    """Load someone's own drawing (dark lines on a light background, or the reverse)."""
    im = Image.open(path).convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("L")
    a = np.asarray(im).astype(np.float32)
    if np.median(a) < 128: a = 255 - a
    m = (a < np.median(a) - 50).astype(np.uint8) * 255
    h, w = m.shape; s = max(h, w)
    q = np.zeros((s, s), np.uint8); q[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    k = max(1, round(s / SIZE))
    return hint(cv2.resize(cv2.dilate(q, np.ones((k, k), np.uint8)), (SIZE, SIZE), interpolation=cv2.INTER_AREA))

def draw_cat(path, follow=0.7, n=4, seed=0):
    """Use after training: draw_cat('/kaggle/input/my-drawings/car.png', follow=0.7)
    follow: 1 = stick closely to my lines, 0 = just take them as inspiration."""
    sk = read_drawing(path)[None].repeat(n, 0)
    sheet([torch.cat([as_paper(sk[:1]).to(dev), generate(trained, sk, 1 - follow, seed)])], f"{OUT}/my_cat.png", scale=2)

def show_mine(net):
    mine = sorted(p for e in ("png", "jpg", "jpeg", "webp") for p in glob.glob(f"{INPUT}/**/my-drawings/**/*.{e}", recursive=True))[:12]
    if not mine:
        return print("No 'my-drawings' input attached, so no own drawings were turned into cats.")
    print(f"Your own drawings ({len(mine)}). Below: following closely, then loosely:")
    sk = np.stack([read_drawing(p) for p in mine])
    sheet([as_paper(sk), generate(net, sk, 0.15, 1), generate(net, sk, 0.5, 2), generate(net, sk, 0.85, 3)], f"{OUT}/my_drawings.png")

def draw_only():
    found = [MODEL] if os.path.exists(MODEL) else glob.glob(f"{INPUT}/**/sketch2cat_model.pt", recursive=True)
    if not found:
        raise RuntimeError("MAX_HOURS = 0 only draws, and needs a trained model: attach an earlier run's output as input.")
    c = torch.load(max(found, key=os.path.getmtime), map_location="cpu", weights_only=True)
    net = SketchUNet(c["widths"], c["blocks"])
    net.load_state_dict({k: v.float() for k, v in c["model"].items()})
    show_mine(net.to(dev).eval())
    print(f"Saved in {OUT}: my_drawings.png")

# =============================== 5. TRAINING ================================
def main():
    global trained
    if MAX_HOURS <= 0:
        return draw_only()
    net = SketchUNet(WIDTHS, BLOCKS).to(dev)
    loss_fn = FlowLoss(net)
    if N_GPU > 1: loss_fn = nn.DataParallel(loss_fn)
    params = list(net.parameters())
    print(f"Model: {sum(p.numel() for p in params) / 1e6:.1f}M parameters")
    # Try one full-size step now, so a memory problem shows up before the long preparation.
    z = torch.randn(BATCH, 3, SIZE, SIZE, device=dev)
    loss_fn(z, z, torch.rand(BATCH, device=dev), z[:, :2], torch.rand(BATCH, device=dev)).mean().backward()
    net.zero_grad(set_to_none=True); del z
    if AMP:
        print("GPU check passed. Peak memory:", [f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f} GB" for i in range(N_GPU)])
        torch.cuda.empty_cache()

    d = prepare()
    order = np.random.default_rng(0).permutation(len(d["wh"]))
    if d["face"].any():                       # faces have two cut-outs each, so keep them all out of the unseen test set
        face = np.flatnonzero(d["face"])
        order = np.concatenate([order[~d["face"][order]], face])
    n_val = 8 if SMOKE else 256
    val, train = order[:n_val], order[n_val:]
    tests = test_sketches(d, val)
    r = np.random.default_rng(1)
    ve = [example(d, i, r) for i in val]
    vx = torch.from_numpy(np.stack([e[0] for e in ve])); vs = torch.from_numpy(np.stack([e[1] for e in ve]))
    vl = torch.tensor([e[2] for e in ve], dtype=torch.float32)
    g = torch.Generator().manual_seed(2)
    vn, vt = torch.randn(n_val, 3, SIZE, SIZE, generator=g), (torch.arange(n_val) + 0.5) / n_val

    ema = copy.deepcopy(net).eval().requires_grad_(False)   # smoothed copy; makes the better images
    ema_params = list(ema.parameters())
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    step = 0
    found = [CKPT] if os.path.exists(CKPT) else glob.glob(f"{INPUT}/**/sketch2cat_checkpoint.pt", recursive=True)
    if found:
        c = torch.load(max(found, key=os.path.getmtime), map_location="cpu", weights_only=True)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"]); step = c["step"]
        del c
        torch.manual_seed(SEED + step)
        print(f"Resumed from step {step:,}")

    def save():
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)
        torch.save({"model": {k: v.half() for k, v in ema.state_dict().items()}, "widths": WIDTHS, "blocks": BLOCKS}, MODEL + ".tmp")
        os.replace(MODEL + ".tmp", MODEL)

    @torch.no_grad()
    def val_loss():
        tot = 0.0
        for i in range(0, n_val, 32):
            j = slice(i, i + 32)
            tot += FlowLoss(ema)(vx[j].to(dev).float() / 127.5 - 1, vn[j].to(dev), vt[j].to(dev),
                                 vs[j].to(dev).float() / 255, vl[j].to(dev)).sum().item()
        return tot / n_val

    def preview(path, show=True):
        sheet([as_paper(tests), generate(ema, tests, 0.15, 1), generate(ema, tests, 0.5, 2), generate(ema, tests, 0.85, 3)], path, show)

    loader = iter(torch.utils.data.DataLoader(Pairs(d, train, SEED + step), batch_size=None, num_workers=CPUS,
                                              pin_memory=AMP, prefetch_factor=4, multiprocessing_context="fork"))
    first, tag, bad = step, "", 0
    every = 5 if SMOKE else 50
    acc, acc_n = torch.zeros((), device=dev), 0
    next(loader)
    start = last_save = last = time.time()
    limit = MAX_HOURS * 3600
    pb = bar(total=round(MAX_HOURS * 60, 1), desc="Training", bar_format="{desc} {percentage:3.0f}%|{bar:24}| {n:.0f}/{total:.0f} min{postfix}")
    try:
        while (now := time.time() - start) < limit:
            x, sk, loose = (v.to(dev, non_blocking=True) for v in next(loader))
            x, sk = x.float() / 127.5 - 1, sk.float() / 255
            drop = torch.rand(len(x), device=dev) < 0.1                  # sometimes hide the sketch, so it can be emphasised later
            sk, loose = sk * ~drop[:, None, None, None], torch.where(drop, 1.0, loose)
            t = torch.sigmoid(torch.randn(len(x), device=dev) + 0.4)
            t = torch.where(torch.rand_like(t) < 0.1, torch.rand_like(t), t)
            loss = loss_fn(x, torch.randn_like(x), t, sk, loose).mean()
            fade = min(1.0, (1 - now / limit) / 0.2)                     # ease the learning rate down in the last 20%
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (step + 1) / (20 if SMOKE else 1000)) * max(0.05, fade)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            step += 1; acc += loss.detach(); acc_n += 1
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1 - min(0.9995, (1 + step) / (10 + step)))
            if step % every == 0:
                avg, clock = acc.item() / acc_n, time.time()
                bad = 0 if math.isfinite(avg) else bad + 1
                if bad >= 3:
                    raise RuntimeError("Loss stayed NaN. The last saved checkpoint is still good: lower LR and run again.")
                pb.set_postfix_str(f"step {step:,} loss {avg:.4f} {acc_n * BATCH / (clock - last):.0f} img/s{tag}", refresh=False)
                pb.update(min(pb.total, (clock - start) / 60) - pb.n)
                acc.zero_(); acc_n, last = 0, clock
                if clock - last_save > SAVE_MIN * 60 and not bad:
                    vloss = val_loss(); tag = f" test {vloss:.4f}"
                    tqdm.write(f"step {step:,}: training loss {avg:.4f}, loss on unseen cats {vloss:.4f}", file=sys.stdout)
                    save(); preview(f"{OUT}/preview_{step:07d}.png", show=not BATCH_RUN)
                    last_save = last = time.time()
        pb.update(pb.total - pb.n)
    except KeyboardInterrupt:
        print("\nStopped by you; saving.")
    pb.close(); del loader
    if step > first and not bad and all(torch.isfinite(p).all() for p in ema_params): save()

    # ============================== 6. RESULTS ==============================
    trained = ema
    print("\nTop row: drawings. Below: cats that follow the lines closely, medium and loosely.")
    preview(f"{OUT}/results.png")
    print("One drawing, many different cats:")
    many = np.repeat(tests[3 if len(tests) > 4 else 0][None], len(tests), 0)
    sheet([as_paper(many), generate(ema, many, 0.4, 10), generate(ema, many, 0.4, 11)], f"{OUT}/variety.png")
    show_mine(ema)
    print(f"Done at step {step:,}. In {OUT}: results.png, variety.png, sketch2cat_model.pt (for using it), "
          "sketch2cat_checkpoint.pt and cats_prepared.npz (for training longer)")

main()
