import argparse, gc, os, shutil, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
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
    def forward(self, x, emb, lora, ctx, cos, sin,
                la_sq, lb_sq, la_sk, lb_sk, la_sv, lb_sv, la_so, lb_so,
                la_cq, lb_cq, la_ck, lb_ck, la_cv, lb_cv, la_co, lb_co,
                la_fc1, lb_fc1, la_fc2, lb_fc2):
        xn, gt = self._mod(self.ms1, self.ms2, emb, lora, x)
        q, k, v = lmm(self.sq, xn, la_sq, lb_sq), lmm(self.sk, xn, la_sk, lb_sk), lmm(self.sv, xn, la_sv, lb_sv)
        x = x + gt * lmm(self.so, self._attn(q, k, v, self.sqn, self.skn, cos, sin), la_so, lb_so)
        xn, gt = self._mod(self.mc1, self.mc2, emb, lora, x)
        q, k, v = lmm(self.cq, xn, la_cq, lb_cq), lmm(self.ck, ctx, la_ck, lb_ck), lmm(self.cv, ctx, la_cv, lb_cv)
        x = x + gt * lmm(self.co, self._attn(q, k, v, self.cqn, self.ckn, None, None), la_co, lb_co)
        xn, gt = self._mod(self.mm1, self.mm2, emb, lora, x, self.inv_s1)
        return x + gt * lmm(self.fc2, F.gelu(lmm(self.fc1, xn, la_fc1, lb_fc1)), la_fc2, lb_fc2)

def dir_mb(path):
    return sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(path) for fn in fs) / 1_048_576.0

def verify_equiv(sd, k_res):
    torch.manual_seed(7)
    ref = cd.DiTBlk(sd, 0, 256, k_res=1.0, qt_ca=512).eval()
    lm = LoRADiTBlk(sd, 0, 256, k_res=k_res, qt_ca=512).eval()
    xs = (torch.randn(1, cd.D, 1, 1024), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1),
          torch.randn(1, cd.CTX, 1, cd.TCTX), torch.ones(1, cd.DH // 2, 1, 1024), torch.zeros(1, cd.DH // 2, 1, 1024))
    l_in = []
    with torch.no_grad():
        for nm, cin, cout in SLOTS:
            a = torch.randn(1, 1, R, cin) * 0.02
            b = torch.randn(1, 1, cout, R) * 0.02
            getattr(ref, nm).weight.data.add_((b[0, 0] @ a[0, 0]).view(cout, cin, 1, 1))
            l_in.extend([a, b / k_res if nm in ("so", "co", "fc2") else b])
        y_ref = ref(*xs) / k_res
        y_lm = lm(xs[0] / k_res, *xs[1:], *l_in)
        diff = (y_ref - y_lm).abs().max().item()
        assert diff < 1e-4, f"LoRA equiv fail: {diff}"
    print(f"LoRA equivalence OK max_diff={diff:.2e}", flush=True)

def export_one(sd, scales, out_path, s, qt, qt_ca, k_res):
    t0 = time.time()
    mod = LoRADiTBlk(sd, 0, qt, k_res=k_res, qt_ca=qt_ca).eval()
    base_t = (torch.randn(1, cd.D, 1, s), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1),
              torch.randn(1, cd.CTX, 1, cd.TCTX), torch.ones(1, cd.DH // 2, 1, s), torch.zeros(1, cd.DH // 2, 1, s))
    ins = [
        ct.TensorType(name="x", shape=(1, cd.D, 1, s), dtype=np.float16),
        ct.TensorType(name="emb", shape=(1, cd.D, 1, 1), dtype=np.float16),
        ct.TensorType(name="lora", shape=(1, 3 * cd.D, 1, 1), dtype=np.float16),
        ct.TensorType(name="ctx", shape=(1, cd.CTX, 1, cd.TCTX), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, cd.DH // 2, 1, s), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, cd.DH // 2, 1, s), dtype=np.float16),
    ]
    lt = []
    for nm, cin, cout in SLOTS:
        lt.extend([torch.zeros(1, 1, R, cin), torch.zeros(1, 1, cout, R)])
        ins.append(ct.TensorType(name=f"la_{nm}", shape=(1, 1, R, cin), dtype=np.float16))
        ins.append(ct.TensorType(name=f"lb_{nm}", shape=(1, 1, cout, R), dtype=np.float16))
    with torch.no_grad():
        tr = torch.jit.trace(mod, (*base_t, *lt))
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= cd.HID]
    assert len(cops) == 2, f"expected 2 mlp convs got {len(cops)}"
    with blk:
        for k, op in enumerate(cops):
            kind = "fc1" if k == 0 else "fc2"
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(scales[f"0_{kind}_in"]), before_op=op)
                so = mb.const(val=np.float16(scales[f"0_{kind}_out"]), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}
                kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    cto.coreml.linear_quantize_weights(m, config=wcfg).save(out_path)
    print(f"Saved s{s}: {dir_mb(out_path):.2f}MB ({time.time()-t0:.1f}s)", flush=True)
    del mod, tr, prog, m; gc.collect()

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="build/lora_bench")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
verify_equiv(sd, 16.0)
scales = {"0_fc1_in": 0.05, "0_fc1_out": 0.1, "0_fc2_in": 0.05, "0_fc2_out": 0.05}
p1, p2 = os.path.join(args.out_dir, "s1024.mlpackage"), os.path.join(args.out_dir, "s4096.mlpackage")
out = os.path.join(args.out_dir, "lora_b00.mlpackage")
export_one(sd, scales, p1, 1024, 256, 512, 16.0)
export_one(sd, scales, p2, 4096, 128, 512, 16.0)
desc = MultiFunctionDescriptor()
desc.add_function(p1, "main", "s1024")
desc.add_function(p2, "main", "s4096")
desc.default_function_name = "s1024"
save_multifunction(desc, out)
print(f"SIZE s1024={dir_mb(p1):.2f}MB s4096={dir_mb(p2):.2f}MB mf={dir_mb(out):.2f}MB", flush=True)
shutil.rmtree(p1, ignore_errors=True); shutil.rmtree(p2, ignore_errors=True)
