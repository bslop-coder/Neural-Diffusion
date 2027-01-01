import argparse, gc, json, os, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_st import ShardedST

REPO = "unsloth/Krea-2-Turbo"
D, H, KV, DH, HID, KVD = 6144, 48, 12, 128, 16384, 1536
IMG_LEN, TXT_LEN, S_FULL = 4096, 640, 4736
W8_BLKS = {0, 1, 6, 9, 26, 27}
A16_FULL = {0, 6, 9, 26}
A16_W2 = {3, 4, 5, 7, 8, 10, 11, 12, 13}

def mk_c(w, div=1.0):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
    c.weight.data.copy_((w.float() / div).view(w.shape[0], w.shape[1], 1, 1))
    return c

class RMS1(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", (w.float() + 1.0).view(1, -1, 1, 1))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * self.w

class QKRM1(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.h = h
        self.register_buffer("w", (w.float() + 1.0).view(1, 1, DH, 1))
    def forward(self, x, s):
        xh = x.view(1, self.h, DH, s)
        return (xh * torch.rsqrt(xh.pow(2).mean(dim=2, keepdim=True) + 1e-5) * self.w).view(1, self.h * DH, 1, s)

def rope_i(x, cos, sin, h):
    s = x.shape[3]; xh = x.view(1, h, DH // 2, 2, s); x0, x1 = xh[:, :, :, 0], xh[:, :, :, 1]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=3).view(1, h * DH, 1, s)

class Krea2RealBlk(nn.Module):
    def __init__(self, st, bi, k_res, qt=128, kg=6, mt=8):
        super().__init__()
        p = f"transformer_blocks.{bi}"
        self.img_only = bi == 27; self.qt = qt; self.kg = kg; self.mt = mt; self.sc = DH ** -0.5
        tbl = st.get(f"{p}.scale_shift_table").float()
        for k in range(6): self.register_buffer(f"t{k}", tbl[k].view(1, D, 1, 1))
        self.n1 = RMS1(st.get(f"{p}.norm1.weight")); self.n2 = RMS1(st.get(f"{p}.norm2.weight"))
        self.qn = QKRM1(st.get(f"{p}.attn.norm_q.weight"), H); self.kn = QKRM1(st.get(f"{p}.attn.norm_k.weight"), KV)
        self.q = mk_c(st.get(f"{p}.attn.to_q.weight")); self.k = mk_c(st.get(f"{p}.attn.to_k.weight"))
        self.v = mk_c(st.get(f"{p}.attn.to_v.weight")); self.g = mk_c(st.get(f"{p}.attn.to_gate.weight"))
        self.o = mk_c(st.get(f"{p}.attn.to_out.0.weight"), k_res)
        self.w1 = mk_c(st.get(f"{p}.ff.gate.weight")); self.w3 = mk_c(st.get(f"{p}.ff.up.weight"))
        self.w2 = mk_c(st.get(f"{p}.ff.down.weight"), k_res)
    def forward(self, x, ps, sh, pg, qs, qsh, qg, cos, sin, txt_mask):
        ps, sh, pg = ps + self.t0, sh + self.t1, pg + self.t2
        qs, qsh, qg = qs + self.t3, qsh + self.t4, qg + self.t5
        qlen = IMG_LEN if self.img_only else S_FULL
        xn = self.n1(x) * ps + sh
        qxn = xn[:, :, :, :qlen] if self.img_only else xn
        cq = cos[:, :, :, :qlen] if self.img_only else cos
        sq = sin[:, :, :, :qlen] if self.img_only else sin
        q = rope_i(self.qn(self.q(qxn), qlen), cq, sq, H)
        k = rope_i(self.kn(self.k(xn), S_FULL), cos, sin, KV)
        v = self.v(xn); gt = torch.sigmoid(self.g(qxn))
        qc = q.view(1, KV, 4, DH, qlen).permute(0, 3, 1, 2, 4)
        kc = k.view(1, KV, DH, S_FULL).permute(0, 2, 1, 3)
        vc = v.view(1, KV, DH, S_FULL).permute(0, 2, 1, 3)
        grps = []
        for ki in range(0, KV, self.kg):
            ksub, vsub = kc[:, :, ki:ki + self.kg], vc[:, :, ki:ki + self.kg]
            reps = []
            for r in range(4):
                qs_ = []
                for qt_ in torch.split(qc[:, :, ki:ki + self.kg, r, :], self.qt, dim=3):
                    a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qt_, ksub) * self.sc + txt_mask, dim=1)
                    qs_.append(torch.einsum("bkhq,bchk->bchq", a, vsub))
                reps.append(torch.cat(qs_, dim=3))
            grps.append(torch.stack(reps, dim=3).reshape(1, DH, self.kg * 4, qlen))
        ao = torch.cat(grps, dim=2).permute(0, 2, 1, 3).reshape(1, D, 1, qlen)
        xr = x[:, :, :, :qlen] if self.img_only else x
        x = xr + pg * self.o(ao * gt)
        xn2 = self.n2(x) * qs + qsh; stp = qlen // self.mt
        ff = torch.cat([self.w2(F.silu(self.w1(xi)) * self.w3(xi)) for xi in torch.split(xn2, stp, dim=3)], dim=3)
        return x + qg * ff

def apply_a8(prog, bi, scales, k_res):
    if bi in A16_FULL: return 0
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv"]
    assert len(cops) == 29, (bi, len(cops))
    skip = set()
    if bi in A16_W2: skip.add("w2")
    if bi == 4: skip.add("o")
    if bi == 8: skip.add("w1")
    order = ["q", "k", "v", "g", "o"] + ["w1", "w3", "w2"] * 8
    exp_sh = {"q": (D, D), "k": (KVD, D), "v": (KVD, D), "g": (D, D), "o": (D, D), "w1": (HID, D), "w3": (HID, D), "w2": (D, HID)}
    cnt = 0
    with blk:
        for op, sn in zip(cops, order):
            assert tuple(op.inputs["weight"].val.shape[:2]) == exp_sh[sn], (bi, sn, op.inputs["weight"].val.shape)
            if sn in skip: continue
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            si_v = float(scales[f"{bi}_{sn}_in"])
            so_v = float(scales[f"{bi}_{sn}_out"]) / (k_res if sn in ("o", "w2") else 1.0)
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(max(si_v, 1e-4)), before_op=op)
                so = mb.const(val=np.float16(max(so_v, 1e-4)), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op]); cnt += 1
    return cnt

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, required=True); ap.add_argument("--calib", required=True); ap.add_argument("--out-dir", required=True)
args = ap.parse_args(); bi = args.block; os.makedirs(args.out_dir, exist_ok=True); t0 = time.time()
cal = json.load(open(args.calib)); k_res = float(cal["k_res"]); scales = cal["scales"]
st = ShardedST(REPO, "transformer")
mod = Krea2RealBlk(st, bi, k_res).eval()
xs = (torch.randn(1, D, 1, S_FULL), torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1),
      torch.ones(1, D, 1, 1), torch.zeros(1, D, 1, 1), torch.ones(1, D, 1, 1),
      torch.ones(1, 1, DH // 2, S_FULL), torch.zeros(1, 1, DH // 2, S_FULL), torch.zeros(1, S_FULL, 1, 1))
ins = [ct.TensorType(name=nm, shape=((1, 1, DH // 2, S_FULL) if nm in ("cos", "sin") else (1, D, 1, S_FULL if nm == "x" else 1)), dtype=np.float16)
       for nm in ("x", "ps", "sh", "pg", "qs", "qsh", "qg", "cos", "sin")] + [ct.TensorType(name="txt_mask", shape=(1, S_FULL, 1, 1), dtype=np.float16)]
with torch.no_grad(): tr = torch.jit.trace(mod, xs)
prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
del mod, tr; gc.collect()
na8 = apply_a8(prog, bi, scales, k_res)
m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
del prog; gc.collect()
wt = "w8" if bi in W8_BLKS else "w4_kmeans_g16"
if bi in W8_BLKS:
    mq = cto.coreml.linear_quantize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2097152)}))
else:
    mq = cto.coreml.palettize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2097152)}))
out_p = os.path.join(args.out_dir, f"krea2_b{bi:02d}.mlpackage"); mq.save(out_p)
sz = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(out_p) for fn in fs) / 1048576.0
print(f"SAVED krea2_b{bi:02d} wt={wt} a8={na8}/29 k_res={k_res} sz={sz:.1f}MB ({time.time()-t0:.1f}s)", flush=True)
