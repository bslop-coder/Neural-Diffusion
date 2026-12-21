import argparse, gc, math, os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

D, CTX, H, DH, HID, LORA, TCTX, S = 2048, 1024, 16, 128, 8192, 256, 128, 4096

def safe_ln_ch(x, eps=1e-6):
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps)

class RMS4D(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, 1, DH, 1))
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=2, keepdim=True) + 1e-6) * self.w

def rope4d(x, cos, sin):
    c, s = cos.view(1, 1, DH // 2, -1), sin.view(1, 1, DH // 2, -1)
    x1, x2 = torch.chunk(x, 2, dim=2)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=2)

class BlkQT(nn.Module):
    def __init__(self, qt, row_sm):
        super().__init__()
        self.qt, self.row_sm = qt, row_sm
        self.sq, self.sk, self.sv, self.so = [nn.Conv2d(D, D, 1, bias=False) for _ in range(4)]
        self.cq, self.co = nn.Conv2d(D, D, 1, bias=False), nn.Conv2d(D, D, 1, bias=False)
        self.ck, self.cv = nn.Conv2d(CTX, D, 1, bias=False), nn.Conv2d(CTX, D, 1, bias=False)
        self.fc1, self.fc2 = nn.Conv2d(D, HID, 1, bias=False), nn.Conv2d(HID, D, 1, bias=False)
        for m in (self.sq, self.sk, self.sv, self.so, self.cq, self.ck, self.cv, self.co, self.fc1, self.fc2):
            nn.init.normal_(m.weight, std=0.02)
        self.qn, self.kn, self.cqn, self.ckn = RMS4D(), RMS4D(), RMS4D(), RMS4D()
        self.scale = 1.0 / math.sqrt(DH)
        self.ms = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))
        self.mc = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))
        self.mm = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))

    def _mod(self, m, emb, x):
        sh, sc, gt = m(emb).chunk(3, dim=1)
        return safe_ln_ch(x) * (1.0 + sc) + sh, gt

    def _attn(self, q, k, v, qn, kn, cos, sin, tile):
        s, tc = q.shape[3], k.shape[3]
        q4, k4, v4 = qn(q.view(1, H, DH, s)), kn(k.view(1, H, DH, tc)), v.view(1, H, DH, tc)
        if cos is not None:
            q4, k4 = rope4d(q4, cos, sin), rope4d(k4, cos, sin)
        outs = []
        for qi, ki, vi in zip(torch.split(q4, 1, dim=1), torch.split(k4, 1, dim=1), torch.split(v4, 1, dim=1)):
            if tile and s > self.qt:
                qs = []
                kt = ki.transpose(2, 3)
                vt = vi.transpose(2, 3) if self.row_sm else None
                for qti in torch.split(qi, self.qt, dim=3):
                    if self.row_sm:
                        a = torch.softmax(torch.matmul(qti.transpose(2, 3), ki) * self.scale, dim=-1)
                        qs.append(torch.matmul(a, vt).transpose(2, 3))
                    else:
                        a = torch.softmax(torch.matmul(kt, qti) * self.scale, dim=2)
                        qs.append(torch.matmul(vi, a))
                outs.append(torch.cat(qs, dim=3))
            elif self.row_sm:
                a = torch.softmax(torch.matmul(qi.transpose(2, 3), ki) * self.scale, dim=-1)
                outs.append(torch.matmul(a, vi.transpose(2, 3)).transpose(2, 3))
            else:
                a = torch.softmax(torch.matmul(ki.transpose(2, 3), qi) * self.scale, dim=2)
                outs.append(torch.matmul(vi, a))
        return torch.cat(outs, dim=1).reshape(1, D, 1, s)

    def forward(self, x, emb, ctx, cos, sin):
        xn, gt = self._mod(self.ms, emb, x)
        x = x + gt * self.so(self._attn(self.sq(xn), self.sk(xn), self.sv(xn), self.qn, self.kn, cos, sin, True))
        xn, gt = self._mod(self.mc, emb, x)
        x = x + gt * self.co(self._attn(self.cq(xn), self.ck(ctx), self.cv(ctx), self.cqn, self.ckn, None, None, False))
        xn, gt = self._mod(self.mm, emb, x)
        return x + gt * self.fc2(F.gelu(self.fc1(xn)))

def export_one(out_dir, nm, qt, row_sm):
    mod = BlkQT(qt, row_sm).eval()
    with torch.no_grad():
        tr = torch.jit.trace(mod, (torch.randn(1, D, 1, S), torch.randn(1, D, 1, 1), torch.randn(1, CTX, 1, TCTX), torch.ones(1, DH // 2, 1, S), torch.zeros(1, DH // 2, 1, S)))
    ins = [ct.TensorType(name="x", shape=(1, D, 1, S), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="ctx", shape=(1, CTX, 1, TCTX), dtype=np.float16), ct.TensorType(name="cos", shape=(1, DH // 2, 1, S), dtype=np.float16), ct.TensorType(name="sin", shape=(1, DH // 2, 1, S), dtype=np.float16)]
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= HID]
    with blk:
        for op in cops:
            sc = [ScopeInfo(source=k, data=v) for k, v in op.scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                st = mb.const(val=np.float16(0.05), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=st, zero_point=zp, output_dtype="int8", before_op=op), scale=st, zero_point=zp, before_op=op)
                kw = {k: v for k, v in op.inputs.items() if v is not None}
                kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=st, zero_point=zp, output_dtype="int8", before_op=op), scale=st, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cto.coreml.linear_quantize_weights(m, config=wcfg).save(os.path.join(out_dir, f"{nm}.mlpackage"))
    del mod, tr, prog, m
    gc.collect()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(0)
    for nm, qt, rs in [("q1024_t256", 256, False), ("q1024_t512", 512, False), ("q1024_t1024", 1024, False), ("q1024_t512_row", 512, True)]:
        export_one(args.out_dir, nm, qt, rs)
    print("Exported:", sorted(os.listdir(args.out_dir)))
