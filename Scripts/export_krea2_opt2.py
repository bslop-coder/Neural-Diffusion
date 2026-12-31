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

def rms(x): return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)

def rope(x, cos, sin, heads):
    b, _, _, s = x.shape
    xh = x.view(b, heads, 2, DH // 2, s); x0, x1 = xh[:, :, 0], xh[:, :, 1]
    c = cos.view(b, 1, DH // 2, s); sn = sin.view(b, 1, DH // 2, s)
    return torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=2).view(b, heads * DH, 1, s)

class Krea2BlkG(nn.Module):
    def __init__(self, qt, kg, mt):
        super().__init__()
        self.qt = qt; self.kg = kg; self.mt = mt; self.sc = DH ** -0.5
        self.q = nn.Conv2d(D, D, 1, bias=False); self.k = nn.Conv2d(D, KVD, 1, bias=False)
        self.v = nn.Conv2d(D, KVD, 1, bias=False); self.g = nn.Conv2d(D, D, 1, bias=False)
        self.o = nn.Conv2d(D, D, 1, bias=False)
        self.w1 = nn.Conv2d(D, HID, 1, bias=False); self.w3 = nn.Conv2d(D, HID, 1, bias=False)
        self.w2 = nn.Conv2d(HID, D, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.normal_(m.weight, std=0.02)
    def forward(self, x, ps, sh, pg, qs, qsh, qg, cos, sin):
        s = x.shape[3]; xn = rms(x) * ps + sh
        q = rope(self.q(xn), cos, sin, H); k = rope(self.k(xn), cos, sin, KV)
        v = self.v(xn); gt = torch.sigmoid(self.g(xn))
        kc = k.view(1, KV, DH, s).permute(0, 2, 1, 3); vc = v.view(1, KV, DH, s).permute(0, 2, 1, 3)
        outs = []
        for qg4 in q.view(1, H, DH, s).permute(0, 2, 1, 3).split(KV, dim=2):
            for ki in range(0, KV, self.kg):
                qsub, ksub, vsub = qg4[:, :, ki:ki + self.kg], kc[:, :, ki:ki + self.kg], vc[:, :, ki:ki + self.kg]
                qs_ = []
                for qt_ in torch.split(qsub, self.qt, dim=3):
                    a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qt_, ksub) * self.sc, dim=1)
                    qs_.append(torch.einsum("bkhq,bchk->bchq", a, vsub))
                outs.append(torch.cat(qs_, dim=3))
        x = x + pg * self.o(torch.cat(outs, dim=2).permute(0, 2, 1, 3).reshape(1, D, 1, s) * gt)
        xn2 = rms(x) * qs + qsh; st = s // self.mt
        return x + qg * torch.cat([self.w2(F.silu(self.w1(xi)) * self.w3(xi)) for xi in torch.split(xn2, st, dim=3)], dim=3)

def add_a8(prog):
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv"]
    with blk:
        for op in cops:
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(0.05), before_op=op); so = mb.const(val=np.float16(0.05), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    return len(cops)

CFG = {"w4_pal_s2560": (2560, 128, 12, 4, "pal"), "w8_q64_s4352": (4352, 64, 12, 8, "w8"), "w8_kg6_s4352": (4352, 128, 6, 8, "w8"), "w4_pal_kg6_s4352": (4352, 128, 6, 8, "pal")}
ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=tuple(CFG.keys()), required=True); ap.add_argument("--out-dir", required=True)
args = ap.parse_args(); s, qt, kg, mt, wt = CFG[args.variant]; os.makedirs(args.out_dir, exist_ok=True)
t0 = time.time(); torch.manual_seed(0); mod = Krea2BlkG(qt, kg, mt).eval()
xs = (torch.randn(1, D, 1, s), torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1),
      torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1), torch.ones(1, DH // 2, 1, s), torch.zeros(1, DH // 2, 1, s))
ins = [ct.TensorType(name=nm, shape=(1, D if nm not in ("cos", "sin") else DH // 2, 1, s if nm in ("x", "cos", "sin") else 1), dtype=np.float16) for nm in ("x", "ps", "sh", "pg", "qs", "qsh", "qg", "cos", "sin")]
with torch.no_grad(): tr = torch.jit.trace(mod, xs)
prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
del mod, tr; gc.collect(); nc = add_a8(prog)
m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
del prog; gc.collect()
if wt == "w8": m = cto.coreml.linear_quantize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2097152)}))
else: m = cto.coreml.palettize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpPalettizerConfig(mode="uniform", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2097152)}))
out_p = os.path.join(args.out_dir, f"k2g_{args.variant}.mlpackage"); m.save(out_p)
sz = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(out_p) for fn in fs) / 1048576.0
print(f"SAVED {args.variant} s={s} qt={qt} kg={kg} mt={mt} a8={nc} sz={sz:.1f}MB ({time.time()-t0:.1f}s)", flush=True)
