import numpy as np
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


def export_onnx(net, path, opset=17):
    """Export SketchUNet to ONNX: fp32 maths, weights stored as fp16 (half the download)."""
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
        if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 256:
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
