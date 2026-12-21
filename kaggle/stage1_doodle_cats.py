# ============================================================================
# DRAWACAT - STAGE 1: a doodle-cat image generator trained from scratch
# Paste this whole file into ONE Kaggle cell and run it.
#
# Kaggle settings (right sidebar):  Accelerator = GPU T4 x2,  Internet = On
#
# It only does ordinary ML training: no installs, tunnels, web servers, logins,
# background processes or keep-alive tricks. It makes one download (the public
# Quick, Draw! cat file from Google) and stops by itself after MAX_HOURS.
#
# Data: "Quick, Draw!" by Google, licensed CC BY 4.0. Keep this credit if you
# share the model or its images.
# ============================================================================
import copy, glob, json, math, os, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

# ------------------------------- settings -----------------------------------
MAX_HOURS   = 3.0     # training time for this run; it stops and saves after this
BATCH       = 256     # total across both GPUs; lower to 128 if out of memory
LR          = 2e-4
BASE_CH     = 64      # model width
SAVE_MIN    = 10      # minutes between checkpoints and preview images
SAMPLE_STEPS = 40
MAX_IMAGES  = None    # None = use every usable drawing
SIZE        = 64
SEED        = 0
URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/cat.ndjson"

SMOKE = os.environ.get("DRAWACAT_SMOKE") == "1"   # tiny CPU test, not for real use
if SMOKE:
    MAX_HOURS, BATCH, BASE_CH, SAVE_MIN, SAMPLE_STEPS, MAX_IMAGES = 0.01, 8, 32, 0.2, 4, 500

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"
os.makedirs(OUT, exist_ok=True)
CKPT = f"{OUT}/drawacat_stage1.pt"

if not torch.cuda.is_available() and not SMOKE:
    raise RuntimeError("No GPU found. Set Accelerator to 'GPU T4 x2' in the sidebar, then run again.")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_GPU = torch.cuda.device_count()
AMP = dev.type == "cuda"
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
print("PyTorch", torch.__version__, "|", [torch.cuda.get_device_name(i) for i in range(N_GPU)] or "CPU")

# --------------------------------- data -------------------------------------
def find_or_download():
    attached = glob.glob("/kaggle/input/**/cat.ndjson", recursive=True)
    if attached:
        return attached[0]
    path = f"{OUT}/cat.ndjson"
    if not os.path.exists(path):
        print("Downloading cat drawings (77 MB)...")
        try:
            urllib.request.urlretrieve(URL, path + ".part")
        except OSError as e:
            raise RuntimeError("Download failed. Turn Internet on in the sidebar and run again.") from e
        os.replace(path + ".part", path)
    return path

def draw(strokes):
    """Render pen strokes (0-255 coordinates) as a centred, smooth 64x64 image."""
    big = SIZE * 4
    xs = [x for s in strokes for x in s[0]]
    ys = [y for s in strokes for y in s[1]]
    scale = (big - 32) / 255
    ox = (big - (max(xs) + min(xs)) * scale) / 2
    oy = (big - (max(ys) + min(ys)) * scale) / 2
    im = Image.new("L", (big, big), 255)
    d = ImageDraw.Draw(im)
    for s in strokes:
        pts = [(x * scale + ox, y * scale + oy) for x, y in zip(s[0], s[1])]
        if len(pts) > 1:
            d.line(pts, fill=0, width=7, joint="curve")
        else:
            x, y = pts[0]
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=0)
    return np.asarray(im.resize((SIZE, SIZE), Image.BOX), dtype=np.uint8)

def load_data():
    t0, imgs = time.time(), []
    with open(find_or_download()) as f:
        for line in f:
            r = json.loads(line)
            if r["recognized"] and r["drawing"]:   # skip doodles the game could not recognise
                imgs.append(draw(r["drawing"]))
                if len(imgs) % 20000 == 0:
                    print(f"  prepared {len(imgs):,} drawings")
                if MAX_IMAGES and len(imgs) >= MAX_IMAGES:
                    break
    print(f"{len(imgs):,} drawings ready in {time.time() - t0:.0f}s")
    return torch.from_numpy(np.stack(imgs))[:, None]   # uint8, N x 1 x 64 x 64

# --------------------------------- model ------------------------------------
def zero(m):
    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    return m

class Res(nn.Module):
    def __init__(self, i, o, emb, drop=0.1):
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
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(h.transpose(-1, -2).reshape(B, C, H, W))

class UNet(nn.Module):
    def __init__(self, ch, mults=(1, 2, 3, 4), n_res=2, attn_levels=(2, 3)):   # attention at 16px and 8px
        super().__init__()
        self.ch, emb = ch, ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.down, self.up, skips, c = nn.ModuleList(), nn.ModuleList(), [ch], ch
        for l, m in enumerate(mults):
            for _ in range(n_res):
                self.down.append(nn.ModuleList([Res(c, ch * m, emb), Attn(ch * m) if l in attn_levels else nn.Identity()]))
                c = ch * m; skips.append(c)
            if l < len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1)); skips.append(c)
        self.mid1, self.mida, self.mid2 = Res(c, c, emb), Attn(c), Res(c, c, emb)
        for l, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                self.up.append(nn.ModuleList([Res(c + skips.pop(), ch * m, emb), Attn(ch * m) if l in attn_levels else nn.Identity()]))
                c = ch * m
            if l > 0:
                self.up.append(nn.Conv2d(c, c, 3, padding=1))
        self.outn, self.out = nn.GroupNorm(32, c), zero(nn.Conv2d(c, 1, 3, padding=1))
    def forward(self, x, t):
        f = torch.exp(-math.log(10000) * torch.arange(self.ch // 2, device=x.device) / (self.ch // 2))
        a = t[:, None].float() * 1000 * f[None]
        e = self.temb(torch.cat([a.sin(), a.cos()], 1))
        h = self.inp(x); hs = [h]
        for b in self.down:
            h = b(h) if isinstance(b, nn.Conv2d) else b[1](b[0](h, e))
            hs.append(h)
        h = self.mid2(self.mida(self.mid1(h, e)), e)
        for b in self.up:
            if isinstance(b, nn.Conv2d):
                h = b(F.interpolate(h, scale_factor=2, mode="nearest"))
            else:
                h = b[1](b[0](torch.cat([h, hs.pop()], 1), e))
        return self.out(F.silu(self.outn(h)))

class FlowLoss(nn.Module):
    """Flow matching: mix image and noise, then predict the direction (noise - image)."""
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x, noise, t):
        tt = t[:, None, None, None]
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):   # T4 has no native bf16
            v = self.net((1 - tt) * x + tt * noise, t)
        return (v.float() - (noise - x)).square().mean((1, 2, 3))

@torch.no_grad()
def sample(net, n, seed=None):
    """Start from pure noise (t=1) and follow the learned flow to an image (t=0), Heun steps."""
    g = torch.Generator(dev)
    if seed is None: g.seed()
    else: g.manual_seed(seed)
    net.eval()
    def vel(x, t):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=AMP):
            return net(x, torch.full((len(x),), float(t), device=dev)).float()
    x = torch.randn(n, 1, SIZE, SIZE, device=dev, generator=g)
    ts = torch.linspace(1, 0, SAMPLE_STEPS + 1).tolist()
    for a, b in zip(ts[:-1], ts[1:]):
        v = vel(x, a)
        nxt = x + (b - a) * v
        x = nxt if b == 0 else x + (b - a) * (v + vel(nxt, b)) / 2
    return x.clamp(-1, 1)

def save_grid(x, path, cols=8, show=True):
    a = ((x.cpu().float() + 1) * 127.5).round().clamp(0, 255).byte().numpy()[:, 0]
    rows = math.ceil(len(a) / cols)
    sheet = np.full((rows * SIZE, cols * SIZE), 255, np.uint8)
    for i, im in enumerate(a):
        r, c = divmod(i, cols)
        sheet[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = im
    im = Image.fromarray(sheet).resize((cols * SIZE * 2, rows * SIZE * 2), Image.NEAREST)
    im.save(path)
    if show:
        try:
            from IPython import get_ipython
            from IPython.display import display
            if get_ipython() is not None: display(im)
        except ImportError:
            pass

# -------------------------------- training ----------------------------------
def main():
    data = load_data().to(dev)
    net = UNet(BASE_CH).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)   # smoothed copy; makes the better images
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    step = 0
    print(f"Model: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters")

    # Resume from this session, or from an earlier run's output attached as input.
    found = [CKPT] if os.path.exists(CKPT) else glob.glob("/kaggle/input/**/drawacat_stage1.pt", recursive=True)
    if found:
        c = torch.load(max(found, key=os.path.getmtime), map_location=dev, weights_only=True)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"]); step = c["step"]
        torch.manual_seed(SEED + step)
        print(f"Resumed from step {step:,}")

    def save():
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "base_ch": BASE_CH}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)   # never leaves a half-written checkpoint

    loss_fn = FlowLoss(net)
    if N_GPU > 1:
        loss_fn = nn.DataParallel(loss_fn)
    params, ema_params = list(net.parameters()), list(ema.parameters())
    start = last_save = last_log = time.time()
    first, log_step, total = step, step, torch.zeros((), device=dev)
    try:
        while time.time() - start < MAX_HOURS * 3600:
            net.train()
            x = data[torch.randint(len(data), (BATCH,), device=dev)].float() / 127.5 - 1
            flip = torch.rand(BATCH, 1, 1, 1, device=dev) < 0.5
            x = torch.where(flip, x.flip(3), x)
            t = torch.sigmoid(torch.randn(BATCH, device=dev))
            loss = loss_fn(x, torch.randn_like(x), t).mean()
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (step + 1) / 1000)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1 - min(0.9995, (1 + step) / (10 + step)))
            total += loss.detach()

            if step % (5 if SMOKE else 200) == 0:
                avg, now = total.item() / (step - log_step), time.time()
                if not math.isfinite(avg):
                    raise RuntimeError("Loss became NaN. The last saved checkpoint is still good: lower LR and rerun.")
                print(f"step {step:,} | loss {avg:.4f} | {(step - log_step) * BATCH / (now - last_log):,.0f} img/s"
                      f" | {(now - start) / 60:.0f}/{MAX_HOURS * 60:.0f} min")
                total.zero_(); log_step, last_log = step, now
                if now - last_save > SAVE_MIN * 60:
                    save(); save_grid(sample(ema, 16, seed=1), f"{OUT}/preview_{step:07d}.png")
                    last_save = last_log = time.time()
    except KeyboardInterrupt:
        print("Stopped by you; saving.")
    if step > first and math.isfinite(total.item()):
        save()

    # ------------------------------- results --------------------------------
    print("\nNew cats:")
    cats = sample(ema, 64)
    save_grid(cats, f"{OUT}/cats.png")

    print("Copy check: top row = generated, bottom row = closest training drawing")
    q, best_d, best_i = cats[:8].flatten(1), torch.full((8,), 1e9, device=dev), torch.zeros(8, dtype=torch.long, device=dev)
    for i in range(0, len(data), 4096):
        d, j = torch.cdist(q, data[i:i + 4096].flatten(1).float() / 127.5 - 1).min(1)
        better = d < best_d
        best_d, best_i = torch.where(better, d, best_d), torch.where(better, j + i, best_i)
    save_grid(torch.cat([cats[:8], data[best_i].float() / 127.5 - 1]), f"{OUT}/copy_check.png")
    print(f"Done at step {step:,}. Files are in {OUT}: cats.png, copy_check.png, drawacat_stage1.pt")

main()
