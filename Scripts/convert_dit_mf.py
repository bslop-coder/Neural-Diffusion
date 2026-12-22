import argparse, gc, json, os, shutil, sys, time
import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd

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

def verify_equiv(sd, k_res):
    ms, mh = MFStem(sd, k_res).eval(), MFHead(sd).eval()
    with torch.no_grad():
        for hp, wp in ((32, 32), (48, 64)):
            os_, oh = cd.DiTStem(sd, k_res).eval(), cd.DiTHead(sd, hp, wp).eval()
            lat, ts = torch.randn(1, 16, hp * 2, wp * 2), torch.randn(1, cd.D, 1, 1)
            xp = torch.cat([lat, torch.zeros(1, 1, hp * 2, wp * 2)], dim=1).view(1, 17, hp, 2, wp, 2).permute(0, 1, 3, 5, 2, 4).reshape(1, 68, 1, hp * wp)
            d1 = (os_(lat, ts)[0] - ms(xp, ts)[0]).abs().max().item()
            assert d1 < 1e-5, f"stem mismatch {hp}x{wp}: {d1}"
            x, emb, lora = torch.randn(1, cd.D, 1, hp * wp), torch.randn(1, cd.D, 1, 1), torch.randn(1, 3 * cd.D, 1, 1)
            yp = mh(x, emb, lora).view(1, 2, 2, 16, hp, wp).permute(0, 3, 4, 1, 5, 2).reshape(1, 16, hp * 2, wp * 2)
            d2 = (oh(x, emb, lora) - yp).abs().max().item()
            assert d2 < 1e-5, f"head mismatch {hp}x{wp}: {d2}"
    print("Equivalence OK: (32,32) and (48,64) stem/head exact", flush=True)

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
ap.add_argument("--specs", default="1024:256,2304:256,3072:128,4096:128")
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
    assert args.t5_tok
    specs = [(int(a), int(b)) for a, b in (tok.split(":") for tok in args.specs.split(","))]
    for s, qt in specs:
        assert s % qt == 0, (s, qt)
    verify_equiv(sd, args.k_res)
    scales, _, _ = cd.calibrate_real(sd, args.t5_tok, 32, 32, args.k_res, 0.0)
    w8a16_blks = sorted({int(x) for x in args.w8a16_blks.split(",") if x.strip()})
    meta = {"format": "mf", "buckets": [s for s, _ in specs], "qt": {str(s): qt for s, qt in specs}, "chunk": 1, "k_res": args.k_res, "sq_alpha": 0.0, "w8a16_blks": w8a16_blks, "scales": scales}
    json.dump(meta, open(os.path.join(args.out_dir, "dit_meta.json"), "w"))
    export_sh(sd, specs, args.k_res, args.out_dir)
else:
    meta = json.load(open(args.meta_in))
    specs = [(int(s), int(meta["qt"][str(s)])) for s in meta["buckets"]]
    scales, k_res, w8a16_blks = meta["scales"], float(meta["k_res"]), [int(x) for x in meta.get("w8a16_blks", [])]
    for bi in range(args.start, min(28, args.end)):
        t0 = time.time()
        items, tds = [], []
        for s, qt in specs:
            td = os.path.join(args.out_dir, f"_t_b{bi:02d}_{s}")
            os.makedirs(td, exist_ok=True)
            cd.export_chunk(sd, [bi], scales, td, s, qt, k_res, None, None, w8a16_blks)
            items.append((f"s{s}", os.path.join(td, f"dit_b{bi:02d}_{bi:02d}.mlpackage"))); tds.append(td)
        merge_mf(items, os.path.join(args.out_dir, f"dit_b{bi:02d}_{bi:02d}.mlpackage"), tds)
        print(f"Block {bi:02d} MF DONE in {time.time()-t0:.1f}s", flush=True)
print("Exported:", sorted(os.listdir(args.out_dir)), flush=True)
