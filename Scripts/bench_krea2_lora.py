import argparse, gc, os, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

D, H, KV, DH, HID, KVD = 6144, 48, 12, 128, 16384, 1536
SLOTS = [("q", D, D), ("k", D, KVD), ("v", D, KVD), ("g", D, D), ("o", D, D), ("w1", D, HID), ("w3", D, HID), ("w2", HID, D)]

def rms(x): return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)

def rope_i(x, cos, sin, h):
    s = x.shape[3]; xh = x.view(1, h, DH // 2, 2, s); x0, x1 = xh[:, :, :, 0], xh[:, :, :, 1]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=3).view(1, h * DH, 1, s)

def lmm(conv, x, a, b):
    if a is None: return conv(x)
    _, cin, _, sq = x.shape
    return conv(x) + torch.matmul(b, torch.matmul(a, x.view(1, 1, cin, sq))).view(1, b.shape[2], 1, sq)

class K2BenchBlk(nn.Module):
    def __init__(self, r, qt=128, kg=6, mt=8):
        super().__init__()
        self.r = r; self.qt = qt; self.kg = kg; self.mt = mt; self.sc = DH ** -0.5
        self.q = nn.Conv2d(D, D, 1, bias=False); self.k = nn.Conv2d(D, KVD, 1, bias=False)
        self.v = nn.Conv2d(D, KVD, 1, bias=False); self.g = nn.Conv2d(D, D, 1, bias=False)
        self.o = nn.Conv2d(D, D, 1, bias=False)
        self.w1 = nn.Conv2d(D, HID, 1, bias=False); self.w3 = nn.Conv2d(D, HID, 1, bias=False)
        self.w2 = nn.Conv2d(HID, D, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.normal_(m.weight, std=0.02)
    def forward(self, x, ps, sh, pg, qs, qsh, qg, cos, sin, txt_mask, *lr):
        s = x.shape[3]; xn = rms(x) * ps + sh
        lp = [(lr[i * 2], lr[i * 2 + 1]) for i in range(8)] if self.r > 0 else [(None, None)] * 8
        q = rope_i(rms(lmm(self.q, xn, *lp[0]).view(1, H, DH, s)).view(1, D, 1, s), cos, sin, H)
        k = rope_i(rms(lmm(self.k, xn, *lp[1]).view(1, KV, DH, s)).view(1, KVD, 1, s), cos, sin, KV)
        v = lmm(self.v, xn, *lp[2]); gt = torch.sigmoid(lmm(self.g, xn, *lp[3]))
        qc = q.view(1, KV, 4, DH, s).permute(0, 3, 1, 2, 4)
        kc = k.view(1, KV, DH, s).permute(0, 2, 1, 3); vc = v.view(1, KV, DH, s).permute(0, 2, 1, 3)
        grps = []
        for ki in range(0, KV, self.kg):
            ksub, vsub = kc[:, :, ki:ki + self.kg], vc[:, :, ki:ki + self.kg]; reps = []
            for rep in range(4):
                qs_ = []
                for qt_ in torch.split(qc[:, :, ki:ki + self.kg, rep, :], self.qt, dim=3):
                    a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qt_, ksub) * self.sc + txt_mask, dim=1)
                    qs_.append(torch.einsum("bkhq,bchk->bchq", a, vsub))
                reps.append(torch.cat(qs_, dim=3))
            grps.append(torch.stack(reps, dim=3).reshape(1, DH, self.kg * 4, s))
        ao = torch.cat(grps, dim=2).permute(0, 2, 1, 3).reshape(1, D, 1, s)
        x = x + pg * lmm(self.o, ao * gt, *lp[4]); xn2 = rms(x) * qs + qsh; stp = s // self.mt
        ff = torch.cat([lmm(self.w2, F.silu(lmm(self.w1, xi, *lp[5])) * lmm(self.w3, xi, *lp[6]), *lp[7]) for xi in torch.split(xn2, stp, dim=3)], dim=3)
        return x + qg * ff

def add_a8(prog):
    blk = prog.functions["main"]; cops = [op for op in blk.operations if op.op_type == "conv"]
    assert len(cops) == 29, len(cops)
    with blk:
        for op in cops:
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op); si = mb.const(val=np.float16(0.05), before_op=op); so = mb.const(val=np.float16(0.05), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True); blk.remove_ops([op])

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--wt", choices=("w4", "w8"), required=True)
ap.add_argument("--a8", action="store_true"); ap.add_argument("--s", type=int, required=True)
ap.add_argument("--rank", type=int, default=0); ap.add_argument("--out-dir", required=True)
args = ap.parse_args(); os.makedirs(args.out_dir, exist_ok=True); t0 = time.time(); torch.manual_seed(0)
mod = K2BenchBlk(args.rank).eval()
xs = [torch.randn(1, D, 1, args.s)] + [torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1)] * 2 + [torch.ones(1, 1, DH // 2, args.s), torch.zeros(1, 1, DH // 2, args.s), torch.zeros(1, args.s, 1, 1)]
ins = [ct.TensorType(name=nm, shape=((1, 1, DH // 2, args.s) if nm in ("cos", "sin") else (1, D, 1, args.s if nm == "x" else 1)), dtype=np.float16) for nm in ("x", "ps", "sh", "pg", "qs", "qsh", "qg", "cos", "sin")] + [ct.TensorType(name="txt_mask", shape=(1, args.s, 1, 1), dtype=np.float16)]
if args.rank > 0:
    for nm, ci, co in SLOTS:
        xs.extend([torch.zeros(1, 1, args.rank, ci), torch.zeros(1, 1, co, args.rank)])
        ins.extend([ct.TensorType(name=f"la_{nm}", shape=(1, 1, args.rank, ci), dtype=np.float16), ct.TensorType(name=f"lb_{nm}", shape=(1, 1, co, args.rank), dtype=np.float16)])
with torch.no_grad(): tr = torch.jit.trace(mod, tuple(xs))
prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
del mod, tr; gc.collect()
if args.a8: add_a8(prog)
m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
del prog; gc.collect()
if args.wt == "w8": m = cto.coreml.linear_quantize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2097152)}))
else: m = cto.coreml.palettize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpPalettizerConfig(mode="uniform", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2097152)}))
out_p = os.path.join(args.out_dir, f"{args.name}.mlpackage"); m.save(out_p)
sz = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(out_p) for fn in fs) / 1048576.0
print(f"SAVED {args.name} sz={sz:.1f}MB ({time.time()-t0:.1f}s)", flush=True)
