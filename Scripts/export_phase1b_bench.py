import argparse
import gc
import math
import os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C, H, D, MLP, CTX_C, CTX_S, S, NB = 2048, 16, 128, 8192, 1024, 512, 1024, 4


def safe_ln(x):
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + 1e-6)


class RMSNorm4D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 1, dim, 1))

    def forward(self, x):
        xs = x * 0.0625
        return x * (torch.rsqrt((xs * xs).mean(dim=2, keepdim=True) + 1e-6) * 0.0625) * self.weight


def rope_4d(t, cos, sin):
    t1, t2 = torch.split(t, 64, dim=2)
    return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=2)


class AnimaAttn4D(nn.Module):
    def __init__(self, kv_dim, is_self, kv_s):
        super().__init__()
        self.is_self, self.kv_s = is_self, kv_s
        self.q_proj = nn.Conv2d(C, C, 1, bias=False)
        self.k_proj = nn.Conv2d(kv_dim, C, 1, bias=False)
        self.v_proj = nn.Conv2d(kv_dim, C, 1, bias=False)
        self.o_proj = nn.Conv2d(C, C, 1, bias=False)
        self.q_norm = RMSNorm4D(D)
        self.k_norm = RMSNorm4D(D)
        self.scale = 1.0 / math.sqrt(D)

    def forward(self, x, kv, cos, sin):
        q = self.q_norm(self.q_proj(x).view(1, H, D, S))
        k = self.k_norm(self.k_proj(kv).view(1, H, D, self.kv_s))
        v = self.v_proj(kv).view(1, H, D, self.kv_s).permute(0, 1, 3, 2)
        if self.is_self:
            q = rope_4d(q, cos, sin)
            k = rope_4d(k, cos, sin)
        q = q.permute(0, 1, 3, 2) * self.scale
        hg = []
        for qg, kg, vg in zip(torch.split(q, 4, 1), torch.split(k, 4, 1), torch.split(v, 4, 1)):
            chunks = [torch.matmul(F.softmax(torch.matmul(qc, kg), dim=-1), vg) for qc in torch.split(qg, 512, 2)]
            hg.append(torch.cat(chunks, dim=2))
        return self.o_proj(torch.cat(hg, dim=1).permute(0, 1, 3, 2).reshape(1, C, 1, S))


class AnimaBlock4D(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = AnimaAttn4D(C, True, S)
        self.ca = AnimaAttn4D(CTX_C, False, CTX_S)
        self.l1 = nn.ModuleList([nn.Conv2d(C, 1024, 1, bias=False) for _ in range(8)])
        self.l2 = nn.ModuleList([nn.Conv2d(1024, C, 1, bias=False) for _ in range(8)])

    def forward(self, x, ctx, cos, sin, m):
        vs = [t.view(1, C, 1, 1) for t in torch.split(m, 1, dim=1)]
        h_sa = safe_ln(x) * (1.0 + vs[1]) + vs[0]
        x = x + vs[2] * self.sa(h_sa, h_sa, cos, sin)
        h_ca = safe_ln(x) * (1.0 + vs[4]) + vs[3]
        x = x + vs[5] * self.ca(h_ca, ctx, cos, sin)
        h_m = safe_ln(x) * (1.0 + vs[7]) + vs[6]
        acc = self.l2[0](F.gelu(self.l1[0](h_m)))
        for j in range(1, 8):
            acc = acc + self.l2[j](F.gelu(self.l1[j](h_m)))
        return x + vs[8] * acc


class AnimaChunk4(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([AnimaBlock4D() for _ in range(NB)])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, ctx, cos, sin, mods):
        ms = torch.split(mods.view(NB, 9, C, 1), 1, dim=0)
        for blk, m in zip(self.blocks, ms):
            x = blk(x, ctx, cos, sin, m)
        return x


def get_sc(op, ScopeInfo, ScopeSource):
    sc = [ScopeInfo(source=k, data=v) for k, v in op.scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
    if ScopeSource.TORCHSCRIPT_MODULE_NAME not in op.scopes:
        sc.append(ScopeInfo(source=ScopeSource.TORCHSCRIPT_MODULE_NAME, data=["anima"]))
    return sc


def quant_weights_and_save(mlmodel, out_path):
    w_cfg = cto.coreml.OptimizationConfig(
        global_config=None,
        op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")},
    )
    qm = cto.coreml.linear_quantize_weights(mlmodel, config=w_cfg)
    qm.save(out_path)
    del qm
    gc.collect()


def export_all(out_dir):
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
    torch.manual_seed(42)
    model = AnimaChunk4().eval()
    tx, tctx = torch.randn(1, C, 1, S), torch.randn(1, CTX_C, 1, CTX_S)
    ang = torch.linspace(0.0, 6.28, S).view(1, 1, 1, S).expand(1, 1, 64, S)
    tcos, tsin, tmods = torch.cos(ang), torch.sin(ang), torch.randn(1, 1, NB * 9, C) * 0.1
    with torch.no_grad():
        traced = torch.jit.trace(model, (tx, tctx, tcos, tsin, tmods))
    del model, tx, tctx, ang, tcos, tsin, tmods
    gc.collect()
    in_spec = [
        ct.TensorType(name="x", shape=(1, C, 1, S), dtype=np.float16),
        ct.TensorType(name="ctx", shape=(1, CTX_C, 1, CTX_S), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, 1, 64, S), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, 1, 64, S), dtype=np.float16),
        ct.TensorType(name="mods", shape=(1, 1, NB * 9, C), dtype=np.float16),
    ]
    out_spec = [ct.TensorType(name="y", dtype=np.float16)]
    m_w8 = ct.convert(traced, inputs=in_spec, outputs=out_spec, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    quant_weights_and_save(m_w8, os.path.join(out_dir, "anima4_w8a16.mlpackage"))
    del m_w8
    gc.collect()
    for mode in ["hybrid", "dyn"]:
        prog = ct.convert(traced, inputs=in_spec, outputs=out_spec, convert_to="milinternal", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        blk = prog.functions["main"]
        conv_ops = [op for op in blk.operations if op.op_type == "conv"]
        dq_cache = {}
        with blk:
            with mb.scope(*get_sc(conv_ops[0], ScopeInfo, ScopeSource)):
                zp = mb.const(val=np.int8(0), before_op=conv_ops[0])
                si_st = mb.const(val=np.float16(0.02), before_op=conv_ops[0])
                adq = mb.const(val=np.float16(1.0 / 127.0), before_op=conv_ops[0])
                eps = mb.const(val=np.float16(1e-3), before_op=conv_ops[0])
                one = mb.const(val=np.float16(1.0), before_op=conv_ops[0])
            for op in conv_ops:
                parts = {p for t in op.scopes.get(ScopeSource.TORCHSCRIPT_MODULE_NAME, []) for p in t.split(".")}
                if mode == "hybrid" and (parts & {"o_proj", "l2"}):
                    continue
                with mb.scope(*get_sc(op, ScopeInfo, ScopeSource)):
                    if mode == "hybrid":
                        qx = mb.quantize(input=op.x, scale=si_st, zero_point=zp, output_dtype="int8", before_op=op)
                        dqx = mb.dequantize(input=qx, scale=si_st, zero_point=zp, before_op=op)
                        kw = {k: v for k, v in op.inputs.items() if v is not None}
                        kw["x"] = dqx
                        qy = mb.quantize(input=mb.conv(**kw, before_op=op), scale=si_st, zero_point=zp, output_dtype="int8", before_op=op)
                        out = mb.dequantize(input=qy, scale=si_st, zero_point=zp, before_op=op)
                    else:
                        if op.x not in dq_cache:
                            s = mb.maximum(x=mb.reduce_max(x=mb.abs(x=op.x, before_op=op), axes=[1], keep_dims=True, before_op=op), y=eps, before_op=op)
                            xn = mb.mul(x=op.x, y=mb.real_div(x=one, y=s, before_op=op), before_op=op)
                            qx = mb.quantize(input=xn, scale=adq, zero_point=zp, output_dtype="int8", before_op=op)
                            dq_cache[op.x] = (mb.dequantize(input=qx, scale=adq, zero_point=zp, before_op=op), s)
                        dqx, s = dq_cache[op.x]
                        kw = {k: v for k, v in op.inputs.items() if v is not None}
                        kw["x"] = dqx
                        out = mb.mul(x=mb.conv(**kw, before_op=op), y=s, before_op=op)
                blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=out, force_replace=True)
                blk.remove_ops([op])
        qm = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
        quant_weights_and_save(qm, os.path.join(out_dir, f"anima4_{mode}.mlpackage"))
        del prog, qm
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_all(args.out_dir)
    print("Exported:", sorted(os.listdir(args.out_dir)))
