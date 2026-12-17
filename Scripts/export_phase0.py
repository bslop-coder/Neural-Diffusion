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

C, H, D, MLP, S, N_BLOCKS = 2048, 16, 128, 5120, 4096, 2


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        xs = x * 0.0625
        ms = torch.mean(xs * xs, dim=1, keepdim=True) + 1e-4
        return x * (torch.rsqrt(ms) * 0.0625) * self.weight


def apply_rope(t, cos, sin):
    t1, t2 = torch.split(t, 64, dim=2)
    return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=2)


class SingleStreamBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = RMSNorm(C)
        self.q = nn.Conv2d(C, C, 1, bias=False)
        self.k = nn.Conv2d(C, C, 1, bias=False)
        self.v = nn.Conv2d(C, C, 1, bias=False)
        self.o = nn.Conv2d(C, C, 1, bias=False)
        self.n2 = RMSNorm(C)
        self.gate = nn.Conv2d(C, MLP, 1, bias=False)
        self.up = nn.Conv2d(C, MLP, 1, bias=False)
        self.down = nn.Conv2d(MLP, C, 1, bias=False)
        self.scale = 1.0 / math.sqrt(D)

    def forward(self, x, cos, sin):
        h = self.n1(x)
        q = apply_rope(self.q(h).view(1, H, D, S), cos, sin).permute(0, 1, 3, 2) * self.scale
        k = apply_rope(self.k(h).view(1, H, D, S), cos, sin)
        v = self.v(h).view(1, H, D, S).permute(0, 1, 3, 2)
        hg = []
        for qg, kg, vg in zip(torch.split(q, 4, 1), torch.split(k, 4, 1), torch.split(v, 4, 1)):
            chunks = [torch.matmul(F.softmax(torch.matmul(qc, kg), dim=-1), vg) for qc in torch.split(qg, 512, 2)]
            hg.append(torch.cat(chunks, dim=2))
        attn = torch.cat(hg, dim=1).permute(0, 1, 3, 2).reshape(1, C, 1, S)
        x = x + self.o(attn)
        m = self.n2(x)
        return x + self.down(F.silu(self.gate(m)) * self.up(m))


class Phase0DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([SingleStreamBlock() for _ in range(N_BLOCKS)])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, cos, sin):
        for b in self.blocks:
            x = b(x, cos, sin)
        return x


def export_phase0a(out_dir):
    torch.manual_seed(42)
    model = Phase0DiT().eval()
    tx = torch.randn(1, C, 1, S)
    ang = torch.linspace(0.0, 6.28, S).view(1, 1, 1, S).expand(1, 1, 64, S)
    tcos, tsin = torch.cos(ang), torch.sin(ang)
    with torch.no_grad():
        traced = torch.jit.trace(model, (tx, tcos, tsin))
    fp16_model = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="x", shape=(1, C, 1, S), dtype=np.float16),
            ct.TensorType(name="cos", shape=(1, 1, 64, S), dtype=np.float16),
            ct.TensorType(name="sin", shape=(1, 1, 64, S), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="y", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    fp16_model.save(os.path.join(out_dir, "dit_fp16.mlpackage"))
    del model, traced, tx, ang
    gc.collect()
    rng = np.random.default_rng(0)
    cos_np = tcos.numpy().astype(np.float16)
    sin_np = tsin.numpy().astype(np.float16)
    samples = [
        {"x": rng.normal(0, 1.0, (1, C, 1, S)).astype(np.float16), "cos": cos_np, "sin": sin_np}
        for _ in range(2)
    ]
    act_cfg = cto.coreml.OptimizationConfig(
        global_config=None,
        op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")},
    )
    w_cfg = cto.coreml.OptimizationConfig(
        global_config=None,
        op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")},
    )
    act_model = cto.coreml.linear_quantize_activations(
        fp16_model, config=act_cfg, sample_data=samples, calibration_op_group_size=2
    )
    del fp16_model, samples
    gc.collect()
    w8a8_model = cto.coreml.linear_quantize_weights(act_model, config=w_cfg)
    w8a8_model.save(os.path.join(out_dir, "dit_w8a8.mlpackage"))
    del act_model, w8a8_model
    gc.collect()


def export_phase0b(out_dir):
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    def save_prog(prog, name):
        m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, skip_model_load=True)
        m.save(os.path.join(out_dir, f"{name}.mlpackage"))

    w_spec = mb.TensorSpec(shape=(1, 1, MLP, C), dtype=types.int8)
    x_i8_spec = mb.TensorSpec(shape=(1, 1, C, S), dtype=types.int8)
    x_f16_spec = mb.TensorSpec(shape=(1, 1, C, S), dtype=types.fp16)

    @mb.program(input_specs=[w_spec, x_i8_spec], opset_version=ct.target.iOS26)
    def p_2in(w, x):
        dq = mb.const(val=np.float16(0.02), name="dq_s")
        wh = mb.dequantize(input=w, scale=dq)
        xh = mb.dequantize(input=x, scale=dq)
        return mb.matmul(x=wh, y=xh, transpose_x=False, transpose_y=False, name="mm")

    @mb.program(input_specs=[w_spec, x_f16_spec], opset_version=ct.target.iOS26)
    def p_inmil(w, x):
        wdq = mb.const(val=np.float16(0.02), name="w_s")
        adq = mb.const(val=np.float16(0.02), name="a_s")
        xq = mb.quantize(input=x, scale=adq, output_dtype="int8")
        xh = mb.dequantize(input=xq, scale=adq)
        wh = mb.dequantize(input=w, scale=wdq)
        return mb.matmul(x=wh, y=xh, transpose_x=False, transpose_y=False, name="mm")

    @mb.program(input_specs=[w_spec, x_f16_spec], opset_version=ct.target.iOS26)
    def p_dyn(w, x):
        wdq = mb.const(val=np.float16(0.02), name="w_s")
        adq = mb.const(val=np.float16(1.0 / 127.0), name="a_s")
        eps = mb.const(val=np.float16(1e-3), name="eps")
        one = mb.const(val=np.float16(1.0), name="one")
        s = mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[2], keep_dims=True), y=eps)
        x_norm = mb.mul(x=x, y=mb.real_div(x=one, y=s))
        xq = mb.quantize(input=x_norm, scale=adq, output_dtype="int8")
        xh = mb.dequantize(input=xq, scale=adq)
        wh = mb.dequantize(input=w, scale=wdq)
        mm_raw = mb.matmul(x=wh, y=xh, transpose_x=False, transpose_y=False)
        return mb.mul(x=mm_raw, y=s, name="mm")

    for prog, name in [(p_2in, "stream_2in_qdq"), (p_inmil, "stream_inmil_qdq"), (p_dyn, "stream_dyn_qdq")]:
        save_prog(prog, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_phase0a(args.out_dir)
    export_phase0b(args.out_dir)
    print("Exported:", sorted(os.listdir(args.out_dir)))
