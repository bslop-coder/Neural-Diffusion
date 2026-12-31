import argparse, gc, os, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

D, H, KV, DH, HID = 6144, 48, 12, 128, 16384
KVD = KV * DH

def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)

def rope(x, cos, sin, heads):
    b, _, _, s = x.shape
    xh = x.view(b, heads, 2, DH // 2, s)
    x0, x1 = xh[:, :, 0], xh[:, :, 1]
    c = cos.view(b, 1, DH // 2, s); sn = sin.view(b, 1, DH // 2, s)
    return torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=2).view(b, heads * DH, 1, s)

class Krea2Blk(nn.Module):
    def __init__(self, qt):
        super().__init__()
        self.qt = qt; self.sc = DH ** -0.5
        self.q = nn.Conv2d(D, D, 1, bias=False)
        self.k = nn.Conv2d(D, KVD, 1, bias=False)
        self.v = nn.Conv2d(D, KVD, 1, bias=False)
        self.g = nn.Conv2d(D, D, 1, bias=False)
        self.o = nn.Conv2d(D, D, 1, bias=False)
        self.w1 = nn.Conv2d(D, HID, 1, bias=False)
        self.w3 = nn.Conv2d(D, HID, 1, bias=False)
        self.w2 = nn.Conv2d(HID, D, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.normal_(m.weight, std=0.02)
    def forward(self, x, ps, sh, pg, qs, qsh, qg, cos, sin):
        s = x.shape[3]
        xn = rms(x) * ps + sh
        q = rope(self.q(xn), cos, sin, H)
        k = rope(self.k(xn), cos, sin, KV)
        v = self.v(xn)
        gt = torch.sigmoid(self.g(xn))
        kc = k.view(1, KV, DH, s).permute(0, 2, 1, 3)
        vc = v.view(1, KV, DH, s).permute(0, 2, 1, 3)
        outs = []
        for gi, qg4 in enumerate(q.view(1, H, DH, s).permute(0, 2, 1, 3).split(KV, dim=2)):
            qs_ = []
            for qt_ in torch.split(qg4, self.qt, dim=3):
                a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qt_, kc) * self.sc, dim=1)
                qs_.append(torch.einsum("bkhq,bchk->bchq", a, vc))
            outs.append(torch.cat(qs_, dim=3))
        ao = torch.cat(outs, dim=2).permute(0, 2, 1, 3).reshape(1, D, 1, s)
        x = x + pg * self.o(ao * gt)
        xn2 = rms(x) * qs + qsh
        return x + qg * self.w2(F.silu(self.w1(xn2)) * self.w3(xn2))

class DynSwiGLU(nn.Module):
    def forward(self, x, w1, w3, w2):
        h1 = torch.matmul(w1, x)
        h3 = torch.matmul(w3, x)
        return torch.matmul(w2, F.silu(h1) * h3)

def add_a8(prog):
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= HID]
    assert len(cops) == 3, len(cops)
    with blk:
        for op in cops:
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(0.05), before_op=op)
                so = mb.const(val=np.float16(0.05), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=("w8a8", "w4_lin_a16", "w4_lin_a8", "w4_pal_a8", "dyn_w8"), required=True)
ap.add_argument("--s", type=int, default=4352)
ap.add_argument("--qt", type=int, default=128)
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
t0 = time.time()
torch.manual_seed(0)
out_p = os.path.join(args.out_dir, f"k2_{args.variant}.mlpackage")
if args.variant == "dyn_w8":
    x = torch.randn(1, D, args.s)
    w1, w3, w2 = torch.randn(1, HID, D) * 0.02, torch.randn(1, HID, D) * 0.02, torch.randn(1, D, HID) * 0.02
    tr = torch.jit.trace(DynSwiGLU().eval(), (x, w1, w3, w2))
    ins = [ct.TensorType(name="x", shape=(1, D, args.s), dtype=np.float16),
           ct.TensorType(name="w1", shape=(1, HID, D), dtype=np.float16),
           ct.TensorType(name="w3", shape=(1, HID, D), dtype=np.float16),
           ct.TensorType(name="w2", shape=(1, D, HID), dtype=np.float16)]
    ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(out_p)
else:
    mod = Krea2Blk(args.qt).eval()
    xs = (torch.randn(1, D, 1, args.s), torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1),
          torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1),
          torch.ones(1, DH // 2, 1, args.s), torch.zeros(1, DH // 2, 1, args.s))
    ins = [ct.TensorType(name="x", shape=(1, D, 1, args.s), dtype=np.float16),
           ct.TensorType(name="ps", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="sh", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="pg", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="qs", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="qsh", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="qg", shape=(1, D, 1, 1), dtype=np.float16),
           ct.TensorType(name="cos", shape=(1, DH // 2, 1, args.s), dtype=np.float16),
           ct.TensorType(name="sin", shape=(1, DH // 2, 1, args.s), dtype=np.float16)]
    with torch.no_grad(): tr = torch.jit.trace(mod, xs)
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    del mod, tr; gc.collect()
    if args.variant in ("w8a8", "w4_lin_a8", "w4_pal_a8"): add_a8(prog)
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    del prog; gc.collect()
    if args.variant == "w8a8":
        wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2097152)})
        m = cto.coreml.linear_quantize_weights(m, config=wcfg)
    elif args.variant in ("w4_lin_a16", "w4_lin_a8"):
        wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32, weight_threshold=2097152)})
        m = cto.coreml.linear_quantize_weights(m, config=wcfg)
    elif args.variant == "w4_pal_a8":
        pcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpPalettizerConfig(mode="uniform", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2097152)})
        m = cto.coreml.palettize_weights(m, config=pcfg)
    m.save(out_p)
sz = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(out_p) for fn in fs) / 1048576.0
print(f"SAVED {args.variant} s={args.s} qt={args.qt} sz={sz:.1f}MB ({time.time()-t0:.1f}s)", flush=True)
