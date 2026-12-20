import argparse
import gc
import os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource

N, K, M, NC = 8192, 2048, 4096, 8

def sv(p, out_dir, nm):
    ct.convert(p, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, skip_model_load=True).save(os.path.join(out_dir, f"{nm}.mlpackage"))
    del p
    gc.collect()

class ChainConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(K, K, 1, bias=False) for _ in range(NC)])
        for m in self.layers:
            nn.init.normal_(m.weight, std=0.02)
    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x

def export_chain_conv(out_dir):
    torch.manual_seed(0)
    mod = ChainConv().eval()
    with torch.no_grad():
        traced = torch.jit.trace(mod, torch.randn(1, K, 1, M))
    in_s = [ct.TensorType(name="x", shape=(1, K, 1, M), dtype=np.float16)]
    out_s = [ct.TensorType(name="mm", dtype=np.float16)]
    prog = ct.convert(traced, inputs=in_s, outputs=out_s, convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv"]
    with blk:
        sc0 = [ScopeInfo(source=k, data=v) for k, v in cops[0].scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
        with mb.scope(*sc0):
            zp = mb.const(val=np.int8(0), before_op=cops[0])
            st = mb.const(val=np.float16(0.05), before_op=cops[0])
            dqx = mb.dequantize(input=mb.quantize(input=cops[0].x, scale=st, zero_point=zp, output_dtype="int8", before_op=cops[0]), scale=st, zero_point=zp, before_op=cops[0])
        for idx, op in enumerate(cops):
            sc = [ScopeInfo(source=k, data=v) for k, v in op.scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                kw = {k: v for k, v in op.inputs.items() if v is not None}
                if idx == 0:
                    kw["x"] = dqx
                y = mb.conv(**kw, before_op=op)
                dqy = mb.dequantize(input=mb.quantize(input=y, scale=st, zero_point=zp, output_dtype="int8", before_op=op), scale=st, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    w_cfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")})
    m8 = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cto.coreml.linear_quantize_weights(m8, config=w_cfg).save(os.path.join(out_dir, "chain8_conv_w8a8.mlpackage"))
    del mod, traced, prog, m8
    gc.collect()

def export_matmuls(out_dir):
    rng = np.random.default_rng(7)
    w_big = rng.integers(-60, 61, size=(1, 1, N, K), dtype=np.int8)
    r_big = rng.uniform(0.002, 0.005, size=(N,)).astype(np.float16)
    w_ch = [rng.integers(-60, 61, size=(1, 1, K, K), dtype=np.int8) for _ in range(NC)]
    r_ch = [rng.uniform(0.002, 0.005, size=(K,)).astype(np.float16) for _ in range(NC)]
    w_sp = mb.TensorSpec(shape=(1, 1, N, K), dtype=types.int8)
    xi8_sp = mb.TensorSpec(shape=(1, 1, K, M), dtype=types.int8)
    xf16_sp = mb.TensorSpec(shape=(1, 1, K, M), dtype=types.fp16)

    @mb.program(input_specs=[w_sp, xi8_sp], opset_version=ct.target.iOS26)
    def p1(w, x):
        dq = mb.const(val=np.float16(0.02))
        return mb.matmul(x=mb.dequantize(input=w, scale=dq), y=mb.dequantize(input=x, scale=dq), name="mm")
    sv(p1, out_dir, "ns1_2in_scalar")

    @mb.program(input_specs=[xi8_sp], opset_version=ct.target.iOS26)
    def p2(x):
        dq = mb.const(val=np.float16(0.02))
        return mb.matmul(x=mb.dequantize(input=mb.const(val=w_big), scale=dq), y=mb.dequantize(input=x, scale=dq), name="mm")
    sv(p2, out_dir, "ns1_const_scalar")

    @mb.program(input_specs=[xi8_sp], opset_version=ct.target.iOS26)
    def p3(x):
        xh = mb.dequantize(input=x, scale=mb.const(val=np.float16(0.02)))
        return mb.matmul(x=mb.dequantize(input=mb.const(val=w_big), scale=mb.const(val=r_big), axis=2), y=xh, name="mm")
    sv(p3, out_dir, "ns1_const_perch")

    @mb.program(input_specs=[xf16_sp], opset_version=ct.target.iOS26)
    def p4(x):
        a_s = mb.const(val=np.float16(0.05))
        w_s = mb.const(val=np.float16(0.004))
        h = x
        for i in range(NC):
            h = mb.dequantize(input=mb.quantize(input=h, scale=a_s, output_dtype="int8"), scale=a_s)
            wh = mb.dequantize(input=mb.const(val=w_ch[i]), scale=w_s)
            h = mb.matmul(x=wh, y=h)
        return mb.identity(x=h, name="mm")
    sv(p4, out_dir, "chain8_mm_scalar")

    @mb.program(input_specs=[xf16_sp], opset_version=ct.target.iOS26)
    def p5(x):
        a_s = mb.const(val=np.float16(0.05))
        h = x
        for i in range(NC):
            h = mb.dequantize(input=mb.quantize(input=h, scale=a_s, output_dtype="int8"), scale=a_s)
            wh = mb.dequantize(input=mb.const(val=w_ch[i]), scale=mb.const(val=r_ch[i]), axis=2)
            h = mb.matmul(x=wh, y=h)
        return mb.identity(x=h, name="mm")
    sv(p5, out_dir, "chain8_mm_perch")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_chain_conv(args.out_dir)
    export_matmuls(args.out_dir)
    print("Exported:", sorted(os.listdir(args.out_dir)))
