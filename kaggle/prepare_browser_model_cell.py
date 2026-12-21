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

# ---- 3. the website (only for a Hugging Face Space; GitHub Pages serves it already) ----
model_url = f"https://huggingface.co/{repo}/resolve/main/model.onnx"
site_dir = f"{WORK}/{SPACE_NAME}-site"
if MAKE_SPACE:
    import io, shutil, tarfile, urllib.request
    shutil.rmtree(site_dir, ignore_errors=True)
    data = urllib.request.urlopen("https://github.com/Omdeepb69/Felines/archive/refs/heads/main.tar.gz", timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/", 2)
            if m.isfile() and len(parts) == 3 and parts[1] == "docs":
                dest = os.path.join(site_dir, parts[2])
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                open(dest, "wb").write(tar.extractfile(m).read())
    index = open(f"{site_dir}/index.html").read()
    index = re.sub(r'(<meta name="felines-model" content=")[^"]*(")', lambda m: m.group(1) + model_url + m.group(2), index)
    assert model_url in index
    open(f"{site_dir}/index.html", "w").write(index)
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
