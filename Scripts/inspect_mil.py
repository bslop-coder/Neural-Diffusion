import os
import subprocess
import coremltools as ct
import coremltools.optimize as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.makedirs("build/ins", exist_ok=True)
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32, 64)
        self.c = nn.Conv2d(64, 128, 1, bias=False)
    def forward(self, x, ids):
        return F.gelu(self.c(x)), self.emb(ids)

m = Tiny().eval()
with torch.no_grad():
    tr = torch.jit.trace(m, (torch.randn(1, 64, 1, 64), torch.zeros(1, 16, dtype=torch.int32)))
ml = ct.convert(
    tr,
    inputs=[ct.TensorType(name="x", shape=(1, 64, 1, 64), dtype=np.float16), ct.TensorType(name="ids", shape=(1, 16), dtype=np.int32)],
    outputs=[ct.TensorType(name="y", dtype=np.float16), ct.TensorType(name="e", dtype=np.float16)],
    convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True,
)
w_cfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")})
qm = cto.coreml.linear_quantize_weights(ml, config=w_cfg)
qm.save("build/ins/tiny_w8.mlpackage")
subprocess.run(["xcrun", "coremlcompiler", "compile", "build/ins/tiny_w8.mlpackage", "build/ins/"], check=True)
for fn in ["model.mil", "metadata.json"]:
    print(f"=== tiny_w8/{fn} ===")
    print(open(f"build/ins/tiny_w8.mlmodelc/{fn}").read())
print("=== tiny_w8/coremldata.bin hex ===")
print(open("build/ins/tiny_w8.mlmodelc/coremldata.bin", "rb").read().hex())

w_i8 = np.random.randint(-60, 60, size=(128, 64, 1, 1), dtype=np.int8)
sc = np.random.uniform(0.01, 0.03, size=(128,)).astype(np.float16)
@mb.program(input_specs=[mb.TensorSpec(shape=(1, 64, 1, 64), dtype=types.fp16)], opset_version=ct.target.iOS26)
def p_dq(x):
    st = mb.const(val=np.float16(0.02))
    xq = mb.dequantize(input=mb.quantize(input=x, scale=st, output_dtype="int8"), scale=st)
    wq = mb.dequantize(input=mb.const(val=w_i8), scale=mb.const(val=sc), axis=0)
    return mb.conv(x=xq, weight=wq, name="y")
ct.convert(p_dq, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, skip_model_load=True).save("build/ins/dq_conv.mlpackage")
subprocess.run(["xcrun", "coremlcompiler", "compile", "build/ins/dq_conv.mlpackage", "build/ins/"], check=True)
print("=== dq_conv/model.mil ===")
print(open("build/ins/dq_conv.mlmodelc/model.mil").read())
