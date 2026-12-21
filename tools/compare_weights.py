"""Make the same cats with the fp16 and int8 ONNX exports and measure the difference.
Usage: python compare_weights.py <folder with felines.py, config.json, model.safetensors> <out dir> [steps]"""
import importlib.util, json, os, sys, time
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_onnx import export_onnx, check_onnx

src, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
os.makedirs(out, exist_ok=True)
spec = importlib.util.spec_from_file_location("felines", f"{src}/felines.py")
fel = importlib.util.module_from_spec(spec); spec.loader.exec_module(fel)
net = fel.load(src, device="cpu")

paths = {}
for w in ("fp16", "int8"):
    paths[w] = export_onnx(net, f"{out}/model_{w}.onnx", weights=w)
    print(f"{w}: {os.path.getsize(paths[w]) / 1e6:.1f} MB, relative error vs PyTorch {check_onnx(net, paths[w], tol=0.1):.5f}")

doodles = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "doodles.json")))
sketches = []
for word, ds in doodles.items():
    d = ds[0]
    xs = [x for s in d for x in s[0]]; ys = [y for s in d for y in s[1]]
    k = 0.78 * 128 / max(1, max(xs) - min(xs), max(ys) - min(ys))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    im = np.zeros((128, 128), np.uint8)
    for sx, sy in d:
        pts = np.array([[64 + (x - cx) * k, 64 + (y - cy) * k] for x, y in zip(sx, sy)]) * 16
        cv2.polylines(im, [pts.round().astype(np.int32).reshape(-1, 1, 2)], False, 255, 2, cv2.LINE_AA, 4)
    sketches.append(fel.hint(im))
sk = np.stack(sketches).astype(np.float32) / 255
n = len(sk)

def sample(path, seed=7, loose=0.3, guidance=2.0):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(seed).standard_normal((n, 3, 128, 128)).astype(np.float32)
    sk2 = np.concatenate([sk, np.zeros_like(sk)]); lo2 = np.array([loose] * n + [1.0] * n, np.float32)
    def vel(x, t):
        v = s.run(None, {"x": np.concatenate([x, x]), "t": np.full(2 * n, t, np.float32), "sketch": sk2, "loose": lo2})[0]
        g = guidance if t < 0.95 else 1.0
        return v[n:] + g * (v[:n] - v[n:])
    ts = [float(1.5 * u / (1 + 0.5 * u)) for u in np.linspace(1, 0, steps + 1)]
    for a, b in zip(ts[:-1], ts[1:]):
        v = vel(x, a); x2 = x + (b - a) * v
        x = x2 if b == 0 else x + (b - a) * (v + vel(x2, b)) / 2
    return np.clip(x, -1, 1)

imgs = {}
for w in ("fp16", "int8"):
    t0 = time.time(); imgs[w] = sample(paths[w]); print(f"{w}: {n} cats, {steps} steps, {time.time() - t0:.0f}s")
to8 = lambda a: ((a + 1) * 127.5).round().clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
a, b = to8(imgs["fp16"]).astype(int), to8(imgs["int8"]).astype(int)
diff = np.abs(a - b)
print(f"pixel difference (0-255): mean {diff.mean():.2f}, 99th percentile {np.percentile(diff, 99):.0f}, max {diff.max()}")
print("per drawing mean:", [round(float(d.mean()), 2) for d in diff])
paper = (255 - (sk[:, 0] * 255)).clip(0, 255).astype(np.uint8)
rows = [np.concatenate([np.stack([p] * 3, -1) for p in paper], 1), np.concatenate(list(a.astype(np.uint8)), 1),
        np.concatenate(list(b.astype(np.uint8)), 1), np.concatenate(list(np.clip(diff * 4, 0, 255).astype(np.uint8)), 1)]
Image.fromarray(np.concatenate(rows, 0)).resize((n * 256, 4 * 256), Image.NEAREST).save(f"{out}/compare.png")
print("saved", f"{out}/compare.png", "(rows: drawing, fp16, int8, difference x4)")
