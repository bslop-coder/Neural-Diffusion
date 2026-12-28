import argparse, gc, json, os, shutil, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd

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

class LoRAChunk(nn.Module):
    def __init__(self, sd, idxs, qt, k_res=1.0, qt_ca=512):
        super().__init__()
        self.blks = nn.ModuleList([LoRADiTBlk(sd, i, qt, k_res=k_res, qt_ca=qt_ca) for i in idxs])
    def forward(self, x, emb, lora, ctx, cos, sin, *la):
        st = 2 * len(SLOTS)
        for k, blk in enumerate(self.blks):
            x = blk(x, emb, lora, ctx, cos, sin, *la[k * st:(k + 1) * st])
        return x

class MFStem(nn.Module):
    def __init__(self, sd, k_res=1.0):
        super().__init__()
        self.stem = cd.DiTStem(sd, k_res=k_res)
    def forward(self, xp, t_sin):
        return self.stem.xproj(xp), self.stem.tn(t_sin), self.stem.t2(F.silu(self.stem.t1(t_sin)))

class MFHead(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.head = cd.DiTHead(sd, 1, 1)
    def forward(self, x, emb, lora):
        sh, sc = (self.head.m2(self.head.m1(F.silu(emb))) + lora[:, :2 * cd.D, :, :]).chunk(2, dim=1)
        return self.head.lin(cd.safe_ln_ch(x) * (1.0 + sc) + sh)

def dir_mb(path):
    return sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(path) for fn in fs) / 1_048_576.0

def verify_equiv(sd, k_res, lora_r, qt_ca, chunk=1):
    ms, mh = MFStem(sd, k_res).eval(), MFHead(sd).eval()
    with torch.no_grad():
        for hp, wp in ((32, 32), (48, 64)):
            os_, oh = cd.DiTStem(sd, k_res).eval(), cd.DiTHead(sd, hp, wp).eval()
            lat, ts = torch.randn(1, 16, hp * 2, wp * 2), torch.randn(1, cd.D, 1, 1)
            xp = torch.cat([lat, torch.zeros(1, 1, hp * 2, wp * 2)], dim=1).view(1, 17, hp, 2, wp, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 68, 1, hp * wp)
            assert (os_(lat, ts)[0] - ms(xp, ts)[0]).abs().max().item() < 1e-5
            x, emb, lora = torch.randn(1, cd.D, 1, hp * wp), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1)
            yp = mh(x, emb, lora).view(1, 2, 2, 16, hp, wp).permute(0, 3, 4, 1, 5, 2).reshape(1, 16, hp * 2, wp * 2)
            assert (oh(x, emb, lora) - yp).abs().max().item() < 1e-5
        if lora_r > 0:
            torch.manual_seed(7)
            idxs = list(range(chunk))
            refs = [cd.DiTBlk(sd, i, 256, k_res=1.0, qt_ca=qt_ca).eval() for i in idxs]
            lm = LoRAChunk(sd, idxs, 256, k_res=k_res, qt_ca=qt_ca).eval()
            x0 = torch.randn(1, cd.D, 1, 1024)
            rest = (torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1), torch.randn(1, cd.CTX, 1, cd.TCTX), torch.ones(1, cd.DH // 2, 1, 1024), torch.zeros(1, cd.DH // 2, 1, 1024))
            l_in, xr = [], x0
            for ref in refs:
                for nm, cin, cout in SLOTS:
                    aa, bb = torch.randn(1, 1, lora_r, cin) * 0.02, torch.randn(1, 1, cout, lora_r) * 0.02
                    getattr(ref, nm).weight.data.add_((bb[0, 0] @ aa[0, 0]).view(cout, cin, 1, 1))
                    l_in.extend([aa, bb / k_res if nm in ('so', 'co', 'fc2') else bb])
                xr = ref(xr, *rest)
            diff = (xr / k_res - lm(x0 / k_res, *rest, *l_in)).abs().max().item()
            assert diff < 2e-4 * chunk, f'LoRA equiv fail: {diff}'
            print(f'Equivalence OK: stem/head + LoRA c={chunk} r={lora_r} max_diff={diff:.2e}', flush=True)
        else:
            print("Equivalence OK: stem/head exact", flush=True)

def export_lora_chunk(sd, idxs, scales, out_dir, s, qt, qt_ca, k_res, w8a16_blks, r):
    t0 = time.time()
    mod = LoRAChunk(sd, idxs, qt, k_res=k_res, qt_ca=qt_ca).eval()
    bt = (torch.randn(1, cd.D, 1, s), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1),
          torch.randn(1, cd.CTX, 1, cd.TCTX), torch.ones(1, cd.DH // 2, 1, s), torch.zeros(1, cd.DH // 2, 1, s))
    ins = [
        ct.TensorType(name="x", shape=(1, cd.D, 1, s), dtype=np.float16),
        ct.TensorType(name="emb", shape=(1, cd.D, 1, 1), dtype=np.float16),
        ct.TensorType(name="lora", shape=(1, 3 * cd.D, 1, 1), dtype=np.float16),
        ct.TensorType(name="ctx", shape=(1, cd.CTX, 1, cd.TCTX), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, cd.DH // 2, 1, s), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, cd.DH // 2, 1, s), dtype=np.float16),
    ]
    lt, multi = [], len(idxs) > 1
    for k in range(len(idxs)):
        for nm, cin, cout in SLOTS:
            lt.extend([torch.zeros(1, 1, r, cin), torch.zeros(1, 1, cout, r)])
            ins.append(ct.TensorType(name=f"la_b{k}_{nm}" if multi else f"la_{nm}", shape=(1, 1, r, cin), dtype=np.float16))
            ins.append(ct.TensorType(name=f"lb_b{k}_{nm}" if multi else f"lb_{nm}", shape=(1, 1, cout, r), dtype=np.float16))
    with torch.no_grad():
        tr = torch.jit.trace(mod, (*bt, *lt))
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= cd.HID]
    assert len(cops) == 2 * len(idxs), (idxs, len(cops))
    wset = set(w8a16_blks)
    with blk:
        for k, op in enumerate(cops):
            bi, kind = idxs[k // 2], ("fc1" if k % 2 == 0 else "fc2")
            assert op.inputs["weight"].val.shape[0 if kind == "fc1" else 1] == cd.HID, (bi, kind)
            if bi in wset:
                continue
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(scales[f"{bi}_{kind}_in"]), before_op=op)
                so = mb.const(val=np.float16(scales[f"{bi}_{kind}_out"]), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}; kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    nm = f"dit_b{idxs[0]:02d}_{idxs[-1]:02d}.mlpackage"
    cto.coreml.linear_quantize_weights(m, config=wcfg).save(os.path.join(out_dir, nm))
    print(f"Saved {nm} s{s} r={r} w8a8={len(idxs) - len(wset & set(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)
    del mod, tr, prog, m; gc.collect()

def merge_mf(items, out_path, tmp_dirs):
    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    desc = MultiFunctionDescriptor()
    for fn, p in items:
        desc.add_function(p, "main", fn)
    desc.default_function_name = items[0][0]
    save_multifunction(desc, out_path)
    sz = " ".join(f"{fn}={dir_mb(p):.1f}MB" for fn, p in items)
    print(f"MF {os.path.basename(out_path)}: {sz} -> merged={dir_mb(out_path):.1f}MB", flush=True)
    for d in tmp_dirs:
        shutil.rmtree(d, ignore_errors=True)

def export_sh(sd, specs, k_res, out_dir):
    for kind in ("stem", "head"):
        mod = (MFStem(sd, k_res) if kind == "stem" else MFHead(sd)).eval()
        items, tds = [], []
        for s, _ in specs:
            td = os.path.join(out_dir, f"_t_{kind}_{s}")
            os.makedirs(td, exist_ok=True)
            mp = os.path.join(td, f"{kind}.mlpackage")
            with torch.no_grad():
                if kind == "stem":
                    tr = torch.jit.trace(mod, (torch.randn(1, 68, 1, s), torch.randn(1, cd.D, 1, 1)))
                    inps = [ct.TensorType(name="patches", shape=(1, 68, 1, s), dtype=np.float16), ct.TensorType(name="t_sin", shape=(1, cd.D, 1, 1), dtype=np.float16)]
                    outs = [ct.TensorType(name="x", dtype=np.float16), ct.TensorType(name="emb", dtype=np.float16), ct.TensorType(name="lora", dtype=np.float16)]
                else:
                    tr = torch.jit.trace(mod, (torch.randn(1, cd.D, 1, s), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1)))
                    inps = [ct.TensorType(name="x", shape=(1, cd.D, 1, s), dtype=np.float16), ct.TensorType(name="emb", shape=(1, cd.D, 1, 1), dtype=np.float16), ct.TensorType(name="lora", shape=(1, 3 * cd.D, 1, 1), dtype=np.float16)]
                    outs = [ct.TensorType(name="patches", dtype=np.float16)]
                ct.convert(tr, inputs=inps, outputs=outs, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(mp)
            items.append((f"s{s}", mp)); tds.append(td)
        merge_mf(items, os.path.join(out_dir, f"dit_{kind}.mlpackage"), tds)
        del mod; gc.collect()

ap = argparse.ArgumentParser()
ap.add_argument("--specs", default="1024:256,2304:256,3072:128,4096:128,4608:128,6144:128")
ap.add_argument("--qt-ca", type=int, default=512)
ap.add_argument("--lora-rank", type=int, default=32)
ap.add_argument("--chunk", type=int, default=2)
ap.add_argument("--k-res", type=float, default=16.0)
ap.add_argument("--w8a16-blks", default="10,11,12,19,20,21,22,27")
ap.add_argument("--t5-tok", default="")
ap.add_argument("--mode", choices=("meta", "chunks"), required=True)
ap.add_argument("--meta-in", default="")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=28)
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
if args.mode == "meta":
    assert args.t5_tok and args.chunk >= 1
    specs = [(int(a), int(b)) for a, b in (tok.split(":") for tok in args.specs.split(","))]
    for s, qt in specs:
        assert s % qt == 0, (s, qt)
    verify_equiv(sd, args.k_res, args.lora_rank, args.qt_ca, args.chunk)
    scales, _, _ = cd.calibrate_real(sd, args.t5_tok, 32, 32, args.k_res, 0.0)
    w8a16_blks = sorted({int(x) for x in args.w8a16_blks.split(",") if x.strip()})
    meta = {"format": "mf", "buckets": [s for s, _ in specs], "qt": {str(s): qt for s, qt in specs}, "qt_ca": args.qt_ca, "lora_rank": args.lora_rank, "chunk": args.chunk, "k_res": args.k_res, "sq_alpha": 0.0, "w8a16_blks": w8a16_blks, "scales": scales}
    json.dump(meta, open(os.path.join(args.out_dir, "dit_meta.json"), "w"))
    export_sh(sd, specs, args.k_res, args.out_dir)
else:
    meta = json.load(open(args.meta_in))
    specs = [(int(s), int(meta["qt"][str(s)])) for s in meta["buckets"]]
    qt_ca, lora_r, chunk = int(meta.get("qt_ca", 512)), int(meta.get("lora_rank", 0)), int(meta.get("chunk", 1))
    assert chunk >= 1 and args.start % chunk == 0, (chunk, args.start)
    scales, k_res, w8a16_blks = meta["scales"], float(meta["k_res"]), [int(x) for x in meta.get("w8a16_blks", [])]
    for s0 in range(args.start, min(28, args.end), chunk):
        idxs = list(range(s0, min(28, s0 + chunk)))
        tag, t0, items, tds = f"b{idxs[0]:02d}_{idxs[-1]:02d}", time.time(), [], []
        for s, qt in specs:
            td = os.path.join(args.out_dir, f"_t_{tag}_{s}"); os.makedirs(td, exist_ok=True)
            if lora_r > 0: export_lora_chunk(sd, idxs, scales, td, s, qt, qt_ca, k_res, w8a16_blks, lora_r)
            else: cd.export_chunk(sd, idxs, scales, td, s, qt, k_res, None, None, w8a16_blks, qt_ca=qt_ca)
            items.append((f"s{s}", os.path.join(td, f"dit_{tag}.mlpackage"))); tds.append(td)
        merge_mf(items, os.path.join(args.out_dir, f"dit_{tag}.mlpackage"), tds)
        print(f"Chunk {tag} MF DONE in {time.time()-t0:.1f}s", flush=True)
print("Exported:", sorted(os.listdir(args.out_dir)), flush=True)
