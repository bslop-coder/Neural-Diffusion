import argparse
import gc
import os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn

N, K, M, NS = 8192, 2048, 4096, 8
SN = N // NS


class SplitConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(K, SN, 1, bias=False) for _ in range(NS)])
        for m in self.layers:
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        return torch.cat([m(x) for m in self.layers], dim=1)


def export_convs(out_dir):
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
    torch.manual_seed(0)
    mod = SplitConv().eval()
    with torch.no_grad():
        traced = torch.jit.trace(mod, torch.randn(1, K, 1, M))
    in_s = [ct.TensorType(name="x", shape=(1, K, 1, M), dtype=np.float16)]
    out_s = [ct.TensorType(name="mm", dtype=np.float16)]
    w_cfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")})
    m16 = ct.convert(traced, inputs=in_s, outputs=out_s, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cto.coreml.linear_quantize_weights(m16, config=w_cfg).save(os.path.join(out_dir, "fp_conv_w8a16.mlpackage"))
    del m16
    gc.collect()
    prog = ct.convert(traced, inputs=in_s, outputs=out_s, convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv"]
    with blk:
        sc0 = [ScopeInfo(source=k, data=v) for k, v in cops[0].scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
        with mb.scope(*sc0):
            zp = mb.const(val=np.int8(0), before_op=cops[0])
            st = mb.const(val=np.float16(0.02), before_op=cops[0])
            qx = mb.quantize(input=cops[0].x, scale=st, zero_point=zp, output_dtype="int8", before_op=cops[0])
            dqx = mb.dequantize(input=qx, scale=st, zero_point=zp, before_op=cops[0])
        for op in cops:
            sc = [ScopeInfo(source=k, data=v) for k, v in op.scopes.items() if k != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                kw = {k: v for k, v in op.inputs.items() if v is not None}
                kw["x"] = dqx
                qy = mb.quantize(input=mb.conv(**kw, before_op=op), scale=st, zero_point=zp, output_dtype="int8", before_op=op)
                dqy = mb.dequantize(input=qy, scale=st, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    m8 = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cto.coreml.linear_quantize_weights(m8, config=w_cfg).save(os.path.join(out_dir, "fp_conv_w8a8.mlpackage"))
    del mod, traced, prog, m8
    gc.collect()


def export_matmuls(out_dir):
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    rng = np.random.default_rng(7)
    w_i8 = [rng.integers(-60, 61, size=(1, 1, SN, K), dtype=np.int8) for _ in range(NS)]
    r_sc = [rng.uniform(0.01, 0.03, size=(1, 1, SN, 1)).astype(np.float16) for _ in range(NS)]
    r_1d = [r_sc[i].reshape((SN,)) for i in range(NS)]
    def sv(p, nm):
        ct.convert(p, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, skip_model_load=True).save(os.path.join(out_dir, f"{nm}.mlpackage"))
    w_sp = mb.TensorSpec(shape=(1, 1, N, K), dtype=types.int8)
    xi8_sp = mb.TensorSpec(shape=(1, 1, K, M), dtype=types.int8)
    xf16_sp = mb.TensorSpec(shape=(1, 1, K, M), dtype=types.fp16)

    @mb.program(input_specs=[w_sp, xi8_sp], opset_version=ct.target.iOS26)
    def p_2in(w, x):
        dq = mb.const(val=np.float16(0.02))
        xh = mb.dequantize(input=x, scale=dq)
        ts = []
        for i in range(NS):
            wi = mb.slice_by_size(x=w, begin=[0, 0, i * SN, 0], size=[1, 1, SN, K])
            ts.append(mb.matmul(x=mb.dequantize(input=wi, scale=dq), y=xh))
        return mb.concat(values=ts, axis=2, name="mm")
    sv(p_2in, "fp_mm_scalar_2in")

    @mb.program(input_specs=[xf16_sp], opset_version=ct.target.iOS26)
    def p_inmil(x):
        a_s = mb.const(val=np.float16(0.02))
        w_s = mb.const(val=np.float16(1.0 / 127.0))
        xh = mb.dequantize(input=mb.quantize(input=x, scale=a_s, output_dtype="int8"), scale=a_s)
        ts = []
        for i in range(NS):
            wh = mb.dequantize(input=mb.const(val=w_i8[i]), scale=w_s)
            ts.append(mb.mul(x=mb.matmul(x=wh, y=xh), y=mb.const(val=r_sc[i])))
        return mb.concat(values=ts, axis=2, name="mm")
    sv(p_inmil, "fp_mm_scalar_inmil")

    @mb.program(input_specs=[xf16_sp], opset_version=ct.target.iOS26)
    def p_perch(x):
        a_s = mb.const(val=np.float16(0.02))
        xh = mb.dequantize(input=mb.quantize(input=x, scale=a_s, output_dtype="int8"), scale=a_s)
        ts = []
        for i in range(NS):
            wh = mb.dequantize(input=mb.const(val=w_i8[i]), scale=mb.const(val=r_1d[i]), axis=2)
            ts.append(mb.matmul(x=wh, y=xh))
        return mb.concat(values=ts, axis=2, name="mm")
    sv(p_perch, "fp_mm_perch_inmil")

    @mb.program(input_specs=[xf16_sp], opset_version=ct.target.iOS26)
    def p_dyn(x):
        adq = mb.const(val=np.float16(1.0 / 127.0))
        s = mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[2], keep_dims=True), y=mb.const(val=np.float16(1e-3)))
        xn = mb.mul(x=x, y=mb.real_div(x=mb.const(val=np.float16(1.0)), y=s))
        xh = mb.dequantize(input=mb.quantize(input=xn, scale=adq, output_dtype="int8"), scale=adq)
        ts = []
        for i in range(NS):
            wh = mb.dequantize(input=mb.const(val=w_i8[i]), scale=adq)
            ts.append(mb.mul(x=mb.matmul(x=wh, y=xh), y=mb.const(val=r_sc[i])))
        return mb.mul(x=mb.concat(values=ts, axis=2), y=s, name="mm")
    sv(p_dyn, "fp_mm_dyn_n8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_convs(args.out_dir)
    export_matmuls(args.out_dir)
    print("Exported:", sorted(os.listdir(args.out_dir)))
