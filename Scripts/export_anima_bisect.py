import argparse, gc, math, os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

D, CTX, H, DH, HID, LORA, TCTX, S = 2048, 1024, 16, 128, 8192, 256, 128, 1024

def ln_ch(x, safe=True, eps=1e-6):
    if not safe:
        m = x.mean(dim=1, keepdim=True)
        v = ((x - m) ** 2).mean(dim=1, keepdim=True)
        return (x - m) * torch.rsqrt(v + eps)
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps)

class RMSCh(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, DH, 1, 1))
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-6) * self.w

def rope_ch(x, cos, sin):
    x1, x2 = torch.chunk(x, 2, dim=1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=1)

class BisectBlk(nn.Module):
    def __init__(self, use_ln, attn_mode, safe_ln):
        super().__init__()
        self.use_ln, self.attn_mode, self.safe_ln = use_ln, attn_mode, safe_ln
        self.sq, self.sk, self.sv, self.so = [nn.Conv2d(D, D, 1, bias=False) for _ in range(4)]
        self.cq, self.co = nn.Conv2d(D, D, 1, bias=False), nn.Conv2d(D, D, 1, bias=False)
        self.ck, self.cv = nn.Conv2d(CTX, D, 1, bias=False), nn.Conv2d(CTX, D, 1, bias=False)
        self.fc1, self.fc2 = nn.Conv2d(D, HID, 1, bias=False), nn.Conv2d(HID, D, 1, bias=False)
        for m in (self.sq, self.sk, self.sv, self.so, self.cq, self.ck, self.cv, self.co, self.fc1, self.fc2):
            nn.init.normal_(m.weight, std=0.02)
        self.qn, self.kn = RMSCh(), RMSCh()
        self.cqn, self.ckn = RMSCh(), RMSCh()
        self.scale = 1.0 / math.sqrt(DH)
        self.ms = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))
        self.mc = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))
        self.mm = nn.Sequential(nn.SiLU(), nn.Conv2d(D, LORA, 1, bias=False), nn.Conv2d(LORA, 3 * D, 1, bias=False))

    def _attn(self, q, k, v, qn, kn, cos, sin):
        s, tc = q.shape[3], k.shape[3]
        qh = [qn(qi) for qi in torch.split(q, DH, dim=1)]
        kh = [kn(ki) for ki in torch.split(k, DH, dim=1)]
        vh = torch.split(v, DH, dim=1)
        if cos is not None:
            qh = [rope_ch(qi, cos, sin) for qi in qh]
            kh = [rope_ch(ki, cos, sin) for ki in kh]
        if self.attn_mode == "sdpa":
            q4 = torch.cat(qh, dim=1).view(1, H, DH, s).transpose(2, 3)
            k4 = torch.cat(kh, dim=1).view(1, H, DH, tc).transpose(2, 3)
            v4 = v.view(1, H, DH, tc).transpose(2, 3)
            return F.scaled_dot_product_attention(q4, k4, v4).transpose(2, 3).reshape(1, D, 1, s)
        outs = []
        for qi, ki, vi in zip(qh, kh, vh):
            q3, k3, v3 = qi.view(1, DH, s), ki.view(1, DH, tc), vi.view(1, DH, tc)
            a = torch.softmax(torch.bmm(k3.transpose(1, 2), q3) * self.scale, dim=1)
            outs.append(torch.bmm(v3, a).view(1, DH, 1, s))
        return torch.cat(outs, dim=1)

    def _mod(self, m, emb, x):
        if not self.use_ln:
            return x, None
        sh, sc, gt = m(emb).chunk(3, dim=1)
        return ln_ch(x, self.safe_ln) * (1.0 + sc) + sh, gt

    def forward(self, x, emb, ctx, cos, sin):
        xn, gt = self._mod(self.ms, emb, x)
        if self.attn_mode == "none":
            sa = self.so(self.sq(xn) + self.sk(xn) + self.sv(xn))
        else:
            sa = self.so(self._attn(self.sq(xn), self.sk(xn), self.sv(xn), self.qn, self.kn, cos, sin))
        x = x + (sa if gt is None else gt * sa)
        xn, gt = self._mod(self.mc, emb, x)
        if self.attn_mode == "none":
            ca = self.co(self.cq(xn))
        else:
            ca = self.co(self._attn(self.cq(xn), self.ck(ctx), self.cv(ctx), self.cqn, self.ckn, None, None))
        x = x + (ca if gt is None else gt * ca)
        xn, gt = self._mod(self.mm, emb, x)
        ml = self.fc2(F.gelu(self.fc1(xn)))
        return x + (ml if gt is None else gt * ml)

def export_one(out_dir, nm, use_ln, attn_mode, safe_ln):
    mod = BisectBlk(use_ln, attn_mode, safe_ln).eval()
    with torch.no_grad():
        tr = torch.jit.trace(mod, (torch.randn(1, D, 1, S), torch.randn(1, D, 1, 1), torch.randn(1, CTX, 1, TCTX), torch.ones(1, DH // 2, 1, S), torch.zeros(1, DH // 2, 1, S)))
    ins = [ct.TensorType(name="x", shape=(1, D, 1, S), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="ctx", shape=(1, CTX, 1, TCTX), dtype=np.float16), ct.TensorType(name="cos", shape=(1, DH // 2, 1, S), dtype=np.float16), ct.TensorType(name="sin", shape=(1, DH // 2, 1, S), dtype=np.float16)]
    outs = [ct.TensorType(name="y", dtype=np.float16)]
    prog = ct.convert(tr, inputs=ins, outputs=outs, convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and op.inputs["weight"].val.shape[0] >= 1024 and op.inputs["weight"].val.shape[1] >= 1024]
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
    for nm, ul, am, sl in [("b1_conv_gelu", False, "none", True), ("b2_plus_ln_ada", True, "none", True), ("b3_plus_sdpa", True, "sdpa", True), ("b4_plus_split", True, "split", True), ("b5_stdln_split", True, "split", False)]:
        export_one(args.out_dir, nm, ul, am, sl)
    print("Exported:", sorted(os.listdir(args.out_dir)))
