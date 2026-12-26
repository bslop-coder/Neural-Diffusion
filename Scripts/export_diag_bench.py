import argparse, gc, os, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd

R = 32
SLOTS = [
    ("sq", 2048, 2048), ("sk", 2048, 2048), ("sv", 2048, 2048), ("so", 2048, 2048),
    ("cq", 2048, 2048), ("ck", 1024, 2048), ("cv", 1024, 2048), ("co", 2048, 2048),
    ("fc1", 2048, 8192), ("fc2", 8192, 2048),
]

def lmm(conv, x, a, b):
    _, cin, _, sq = x.shape
    return conv(x) + torch.matmul(b, torch.matmul(a, x.view(1, 1, cin, sq))).view(1, b.shape[2], 1, sq)

class LoRADiTBlk(cd.DiTBlk):
    def run_l(self, x, emb, lora, ctx, cos, sin, lp):
        xn, gt = self._mod(self.ms1, self.ms2, emb, lora, x)
        q = lmm(self.sq, xn, lp[0], lp[1])
        k = lmm(self.sk, xn, lp[2], lp[3])
        v = lmm(self.sv, xn, lp[4], lp[5])
        x = x + gt * lmm(self.so, self._attn(q, k, v, self.sqn, self.skn, cos, sin), lp[6], lp[7])
        xn, gt = self._mod(self.mc1, self.mc2, emb, lora, x)
        q = lmm(self.cq, xn, lp[8], lp[9])
        k = lmm(self.ck, ctx, lp[10], lp[11])
        v = lmm(self.cv, ctx, lp[12], lp[13])
        x = x + gt * lmm(self.co, self._attn(q, k, v, self.cqn, self.ckn, None, None), lp[14], lp[15])
        xn, gt = self._mod(self.mm1, self.mm2, emb, lora, x, self.inv_s1)
        return x + gt * lmm(self.fc2, F.gelu(lmm(self.fc1, xn, lp[16], lp[17])), lp[18], lp[19])

class LoRAChunk(nn.Module):
    def __init__(self, sd, idxs, qt, qt_ca, k_res):
        super().__init__()
        self.blks = nn.ModuleList([LoRADiTBlk(sd, i, qt, k_res=k_res, qt_ca=qt_ca) for i in idxs])
    def forward(self, x, emb, lora, ctx, cos, sin, *all_l):
        for k, b in enumerate(self.blks):
            x = b.run_l(x, emb, lora, ctx, cos, sin, all_l[k * 20:(k + 1) * 20])
        return x

def dir_mb(path):
    return sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(path) for fn in fs) / 1_048_576.0

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--s", type=int, required=True)
ap.add_argument("--qt", type=int, required=True)
ap.add_argument("--qt-ca", type=int, required=True)
ap.add_argument("--chunk", type=int, default=1)
ap.add_argument("--lora", type=int, default=1)
ap.add_argument("--out-dir", default="build/diag")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
scales = {f"{i}_{k}_{d}": (0.1 if k == "fc1" and d == "out" else 0.05) for i in range(args.chunk) for k in ("fc1", "fc2") for d in ("in", "out")}
t0 = time.time()
if args.lora == 0:
    cd.export_chunk(sd, list(range(args.chunk)), scales, args.out_dir, args.s, args.qt, 16.0, None, None, (), qt_ca=args.qt_ca)
    src = os.path.join(args.out_dir, f"dit_b00_{args.chunk - 1:02d}.mlpackage")
    dst = os.path.join(args.out_dir, f"{args.name}.mlpackage")
    os.rename(src, dst)
    print(f"DONE {args.name} {dir_mb(dst):.2f}MB ({time.time()-t0:.1f}s)", flush=True)
    sys.exit(0)
idxs = list(range(args.chunk))
mod = LoRAChunk(sd, idxs, args.qt, args.qt_ca, 16.0).eval()
bt = (torch.randn(1, cd.D, 1, args.s), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1),
      torch.randn(1, cd.CTX, 1, cd.TCTX), torch.ones(1, cd.DH // 2, 1, args.s), torch.zeros(1, cd.DH // 2, 1, args.s))
ins = [
    ct.TensorType(name="x", shape=(1, cd.D, 1, args.s), dtype=np.float16),
    ct.TensorType(name="emb", shape=(1, cd.D, 1, 1), dtype=np.float16),
    ct.TensorType(name="lora", shape=(1, 3 * cd.D, 1, 1), dtype=np.float16),
    ct.TensorType(name="ctx", shape=(1, cd.CTX, 1, cd.TCTX), dtype=np.float16),
    ct.TensorType(name="cos", shape=(1, cd.DH // 2, 1, args.s), dtype=np.float16),
    ct.TensorType(name="sin", shape=(1, cd.DH // 2, 1, args.s), dtype=np.float16),
]
lt = []
for k in range(args.chunk):
    for nm, cin, cout in SLOTS:
        lt.extend([torch.zeros(1, 1, R, cin), torch.zeros(1, 1, cout, R)])
        ins.append(ct.TensorType(name=f"la_b{k}_{nm}", shape=(1, 1, R, cin), dtype=np.float16))
        ins.append(ct.TensorType(name=f"lb_b{k}_{nm}", shape=(1, 1, cout, R), dtype=np.float16))
with torch.no_grad():
    tr = torch.jit.trace(mod, (*bt, *lt))
prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
blk = prog.functions["main"]
cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= cd.HID]
assert len(cops) == 2 * args.chunk, len(cops)
with blk:
    for idx_op, op in enumerate(cops):
        bi, kind = idx_op // 2, ("fc1" if idx_op % 2 == 0 else "fc2")
        sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
        with mb.scope(*sc):
            zp = mb.const(val=np.int8(0), before_op=op)
            si = mb.const(val=np.float16(scales[f"{bi}_{kind}_in"]), before_op=op)
            so = mb.const(val=np.float16(scales[f"{bi}_{kind}_out"]), before_op=op)
            dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
            kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
            dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
        blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
        blk.remove_ops([op])
wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
dst = os.path.join(args.out_dir, f"{args.name}.mlpackage")
cto.coreml.linear_quantize_weights(m, config=wcfg).save(dst)
print(f"DONE {args.name} {dir_mb(dst):.2f}MB ({time.time()-t0:.1f}s)", flush=True)
