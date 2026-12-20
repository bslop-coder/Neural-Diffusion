import argparse, gc, math, os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

D, CTX, H, DH, HID, LORA, TCTX = 2048, 1024, 16, 128, 8192, 256, 128

def safe_ln_ch(x, eps=1e-6):
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps)

class RMSCh(nn.Module):
    def __init__(self, c=DH, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.eps) * self.w

def rope_ch(x, cos, sin):
    x1, x2 = torch.chunk(x, 2, dim=1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=1)

class AttnNCHW(nn.Module):
    def __init__(self, cdim, mode):
        super().__init__()
        self.mode = mode
        self.q = nn.Conv2d(D, D, 1, bias=False)
        self.k = nn.Conv2d(cdim, D, 1, bias=False)
        self.v = nn.Conv2d(cdim, D, 1, bias=False)
        self.o = nn.Conv2d(D, D, 1, bias=False)
        self.qn = RMSCh(DH)
        self.kn = RMSCh(DH)
        self.scale = 1.0 / math.sqrt(DH)
        for m in (self.q, self.k, self.v, self.o):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, ctx, cos, sin):
        s, tc = x.shape[3], ctx.shape[3]
        q = self.q(x)
        k = self.k(ctx)
        v = self.v(ctx)
        if self.mode == "none":
            return self.o(q)
        qh = [self.qn(qi) for qi in torch.split(q, DH, dim=1)]
        kh = [self.kn(ki) for ki in torch.split(k, DH, dim=1)]
        vh = torch.split(v, DH, dim=1)
        if cos is not None:
            qh = [rope_ch(qi, cos, sin) for qi in qh]
            kh = [rope_ch(ki, cos, sin) for ki in kh]
        if self.mode == "sdpa":
            q4 = torch.cat(qh, dim=1).view(1, H, DH, s).transpose(2, 3)
            k4 = torch.cat(kh, dim=1).view(1, H, DH, tc).transpose(2, 3)
            v4 = v.view(1, H, DH, tc).transpose(2, 3)
            o4 = F.scaled_dot_product_attention(q4, k4, v4).transpose(2, 3).reshape(1, D, 1, s)
            return self.o(o4)
        outs = []
        for qi, ki, vi in zip(qh, kh, vh):
            q3, k3, v3 = qi.view(1, DH, s), ki.view(1, DH, tc), vi.view(1, DH, tc)
            a = torch.softmax(torch.bmm(k3.transpose(1, 2), q3) * self.scale, dim=1)
            outs.append(torch.bmm(v3, a).view(1, DH, 1, s))
        return self.o(torch.cat(outs, dim=1))

class BlkNCHW(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.sa = AttnNCHW(D, mode)
        self.ca = AttnNCHW(CTX, "split" if mode != "none" else "none")
        self.fc1 = nn.Conv2d(D, HID, 1, bias=False)
        self.fc2 = nn.Conv2d(HID, D, 1, bias=False)
        for m in (self.fc1, self.fc2):
            nn.init.normal_(m.weight, std=0.02)
        self.ms = nn.Sequential(nn.SiLU(), nn.Linear(D, LORA, bias=False), nn.Linear(LORA, 3 * D, bias=False))
        self.mc = nn.Sequential(nn.SiLU(), nn.Linear(D, LORA, bias=False), nn.Linear(LORA, 3 * D, bias=False))
        self.mm = nn.Sequential(nn.SiLU(), nn.Linear(D, LORA, bias=False), nn.Linear(LORA, 3 * D, bias=False))

    def _mod(self, m, emb, x):
        sh, sc, gt = m(emb).view(1, 3 * D, 1, 1).chunk(3, dim=1)
        return safe_ln_ch(x) * (1.0 + sc) + sh, gt

    def forward(self, x, emb, ctx, cos, sin):
        xn, gt = self._mod(self.ms, emb, x)
        x = x + gt * self.sa(xn, xn, cos, sin)
        xn, gt = self._mod(self.mc, emb, x)
        x = x + gt * self.ca(xn, ctx, None, None)
        xn, gt = self._mod(self.mm, emb, x)
        return x + gt * self.fc2(F.gelu(self.fc1(xn)))

class Stack(nn.Module):
    def __init__(self, nb, mode):
        super().__init__()
        self.blks = nn.ModuleList([BlkNCHW(mode) for _ in range(nb)])
    def forward(self, x, emb, ctx, cos, sin):
        for b in self.blks:
            x = b(x, emb, ctx, cos, sin)
        return x

def quantize_w8a8(traced, s):
    ins = [ct.TensorType(name="x", shape=(1, D, 1, s), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D), dtype=np.float16), ct.TensorType(name="ctx", shape=(1, CTX, 1, TCTX), dtype=np.float16), ct.TensorType(name="cos", shape=(1, DH // 2, 1, s), dtype=np.float16), ct.TensorType(name="sin", shape=(1, DH // 2, 1, s), dtype=np.float16)]
    outs = [ct.TensorType(name="y", dtype=np.float16)]
    prog = ct.convert(traced, inputs=ins, outputs=outs, convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv"]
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
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel")})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    return cto.coreml.linear_quantize_weights(m, config=wcfg)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(0)
    cfgs = [("ab1_512_w8a8", 1, 1024, "split"), ("ab4_512_w8a8", 4, 1024, "split"), ("ab1_1024_split", 1, 4096, "split"), ("ab1_1024_sdpa", 1, 4096, "sdpa"), ("ab1_1024_noattn", 1, 4096, "none")]
    for nm, nb, s, mode in cfgs:
        mod = Stack(nb, mode).eval()
        with torch.no_grad():
            tr = torch.jit.trace(mod, (torch.randn(1, D, 1, s), torch.randn(1, D), torch.randn(1, CTX, 1, TCTX), torch.ones(1, DH // 2, 1, s), torch.zeros(1, DH // 2, 1, s)))
        quantize_w8a8(tr, s).save(os.path.join(args.out_dir, f"{nm}.mlpackage"))
        del mod, tr
        gc.collect()
    print("Exported:", sorted(os.listdir(args.out_dir)))
