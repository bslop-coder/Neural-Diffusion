import argparse, gc, json, math, os, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

D, CTX, H, DH, HID, LORA, TCTX = 2048, 1024, 16, 128, 8192, 256, 512

def ld_conv(w, b=None):
    w = w.float()
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=(b is not None))
    with torch.no_grad():
        c.weight.copy_(w.view(w.shape[0], w.shape[1], 1, 1))
        if b is not None:
            c.bias.copy_(b.float())
    return c

def safe_ln_ch(x, eps=1e-6):
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps)

class RMSCh(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, -1, 1, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.eps) * self.w

class RMS4D(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, 1, DH, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=2, keepdim=True) + self.eps) * self.w

def rope4d(x, cos, sin):
    c, s = cos.view(1, 1, DH // 2, -1), sin.view(1, 1, DH // 2, -1)
    x1, x2 = torch.chunk(x, 2, dim=2)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=2)

class DiTStem(nn.Module):
    def __init__(self, sd):
        super().__init__()
        p = "model.diffusion_model"
        self.xproj = ld_conv(sd[f"{p}.x_embedder.proj.1.weight"])
        self.t1 = ld_conv(sd[f"{p}.t_embedder.1.linear_1.weight"])
        self.t2 = ld_conv(sd[f"{p}.t_embedder.1.linear_2.weight"])
        self.tn = RMSCh(sd[f"{p}.t_embedding_norm.weight"])
    def forward(self, x_lat, t_sin):
        b, c, h, w = x_lat.shape
        xp = torch.cat([x_lat, torch.zeros(b, 1, h, w, dtype=x_lat.dtype, device=x_lat.device)], dim=1)
        xp = xp.view(b, c + 1, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, (c + 1) * 4, 1, (h // 2) * (w // 2))
        return self.xproj(xp), self.tn(t_sin), self.t2(F.silu(self.t1(t_sin)))

class DiTHead(nn.Module):
    def __init__(self, sd, hp, wp):
        super().__init__()
        p = "model.diffusion_model.final_layer"
        self.m1 = ld_conv(sd[f"{p}.adaln_modulation.1.weight"])
        self.m2 = ld_conv(sd[f"{p}.adaln_modulation.2.weight"])
        self.lin = ld_conv(sd[f"{p}.linear.weight"])
        self.hp, self.wp = hp, wp
    def forward(self, x, emb, lora):
        sh, sc = (self.m2(self.m1(F.silu(emb))) + lora[:, :2 * D, :, :]).chunk(2, dim=1)
        y = self.lin(safe_ln_ch(x) * (1.0 + sc) + sh)
        return y.view(1, 2, 2, 16, self.hp, self.wp).permute(0, 3, 4, 1, 5, 2).reshape(1, 16, self.hp * 2, self.wp * 2)

class DiTBlk(nn.Module):
    def __init__(self, sd, i, qt):
        super().__init__()
        p = f"model.diffusion_model.blocks.{i}"
        self.qt = qt
        self.sq, self.sk, self.sv, self.so = [ld_conv(sd[f"{p}.self_attn.{k}.weight"]) for k in ("q_proj", "k_proj", "v_proj", "output_proj")]
        self.cq, self.ck, self.cv, self.co = [ld_conv(sd[f"{p}.cross_attn.{k}.weight"]) for k in ("q_proj", "k_proj", "v_proj", "output_proj")]
        self.sqn, self.skn = RMS4D(sd[f"{p}.self_attn.q_norm.weight"]), RMS4D(sd[f"{p}.self_attn.k_norm.weight"])
        self.cqn, self.ckn = RMS4D(sd[f"{p}.cross_attn.q_norm.weight"]), RMS4D(sd[f"{p}.cross_attn.k_norm.weight"])
        self.fc1, self.fc2 = ld_conv(sd[f"{p}.mlp.layer1.weight"]), ld_conv(sd[f"{p}.mlp.layer2.weight"])
        self.ms1, self.ms2 = ld_conv(sd[f"{p}.adaln_modulation_self_attn.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_self_attn.2.weight"])
        self.mc1, self.mc2 = ld_conv(sd[f"{p}.adaln_modulation_cross_attn.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_cross_attn.2.weight"])
        self.mm1, self.mm2 = ld_conv(sd[f"{p}.adaln_modulation_mlp.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_mlp.2.weight"])
        self.scale = 1.0 / math.sqrt(DH)

    def _mod(self, m1, m2, emb, lora, x):
        sh, sc, gt = (m2(m1(F.silu(emb))) + lora).chunk(3, dim=1)
        return safe_ln_ch(x) * (1.0 + sc) + sh, gt

    def _attn(self, q, k, v, qn, kn, cos, sin):
        s, tc = q.shape[3], k.shape[3]
        q4, k4, v4 = qn(q.view(1, H, DH, s)), kn(k.view(1, H, DH, tc)), v.view(1, H, DH, tc)
        if cos is not None:
            q4, k4 = rope4d(q4, cos, sin), rope4d(k4, cos, sin)
        outs = []
        for qi, ki, vi in zip(torch.split(q4, 1, dim=1), torch.split(k4, 1, dim=1), torch.split(v4, 1, dim=1)):
            qc, kc, vc = qi.view(1, DH, 1, s), ki.view(1, DH, 1, tc), vi.view(1, DH, 1, tc)
            qs = []
            for qti in torch.split(qc, self.qt, dim=3):
                a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qti, kc) * self.scale, dim=1)
                qs.append(torch.einsum("bkhq,bchk->bchq", a, vc))
            outs.append(torch.cat(qs, dim=3))
        return torch.cat(outs, dim=1)

    def forward(self, x, emb, lora, ctx, cos, sin, stats=None):
        xn, gt = self._mod(self.ms1, self.ms2, emb, lora, x)
        x = x + gt * self.so(self._attn(self.sq(xn), self.sk(xn), self.sv(xn), self.sqn, self.skn, cos, sin))
        xn, gt = self._mod(self.mc1, self.mc2, emb, lora, x)
        x = x + gt * self.co(self._attn(self.cq(xn), self.ck(ctx), self.cv(ctx), self.cqn, self.ckn, None, None))
        xn, gt = self._mod(self.mm1, self.mm2, emb, lora, x)
        h1 = self.fc1(xn)
        a1 = F.gelu(h1)
        h2 = self.fc2(a1)
        if stats is not None:
            stats.append((xn, h1, a1, h2))
        return x + gt * h2

class Chunk(nn.Module):
    def __init__(self, sd, idxs, qt):
        super().__init__()
        self.blks = nn.ModuleList([DiTBlk(sd, i, qt) for i in idxs])
    def forward(self, x, emb, lora, ctx, cos, sin):
        for b in self.blks:
            x = b(x, emb, lora, ctx, cos, sin)
        return x

def t_sin_vec(tval):
    half = D // 2
    exp = -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half
    ang = float(tval) * torch.exp(exp)
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=0).view(1, D, 1, 1)

def pscale(t):
    flat = t.detach().abs().float().reshape(-1)
    q = torch.quantile(flat[::max(1, flat.numel() // 65536)], 0.9999).item()
    return float(max(q, 0.013) / 127.0)

def export_chunk(sd, idxs, scales, out_dir, s, qt):
    t0 = time.time()
    mod = Chunk(sd, idxs, qt).eval()
    with torch.no_grad():
        tr = torch.jit.trace(mod, (torch.randn(1, D, 1, s), torch.randn(1, D, 1, 1), torch.randn(1, 3 * D, 1, 1), torch.randn(1, CTX, 1, TCTX), torch.ones(1, DH // 2, 1, s), torch.zeros(1, DH // 2, 1, s)))
    ins = [ct.TensorType(name="x", shape=(1, D, 1, s), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="lora", shape=(1, 3 * D, 1, 1), dtype=np.float16), ct.TensorType(name="ctx", shape=(1, CTX, 1, TCTX), dtype=np.float16), ct.TensorType(name="cos", shape=(1, DH // 2, 1, s), dtype=np.float16), ct.TensorType(name="sin", shape=(1, DH // 2, 1, s), dtype=np.float16)]
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= HID]
    assert len(cops) == 2 * len(idxs), f"expected {2*len(idxs)} mlp convs got {len(cops)}"
    with blk:
        for k, op in enumerate(cops):
            bidx = idxs[k // 2]
            kind = "fc1" if (k % 2 == 0) else "fc2"
            sin_v, sout_v = scales[f"{bidx}_{kind}_in"], scales[f"{bidx}_{kind}_out"]
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(sin_v), before_op=op)
                so = mb.const(val=np.float16(sout_v), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}
                kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    nm = f"dit_b{idxs[0]:02d}_{idxs[-1]:02d}.mlpackage"
    cto.coreml.linear_quantize_weights(m, config=wcfg).save(os.path.join(out_dir, nm))
    print("Saved:", nm, f"({time.time() - t0:.1f}s)", flush=True)
    del mod, tr, prog, m
    gc.collect()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=512)
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--qt", type=int, default=256)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--calib-h", type=int, default=512)
    ap.add_argument("--calib-w", type=int, default=512)
    ap.add_argument("--mode", choices=("all", "meta", "chunks"), default="all")
    ap.add_argument("--meta-in", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=28)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    hp, wp = args.h // 16, args.w // 16
    s = hp * wp
    sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
    if args.mode in ("all", "meta"):
        stem = DiTStem(sd).eval()
        head = DiTHead(sd, hp, wp).eval()
        torch.manual_seed(0)
        samples = []
        with torch.no_grad():
            chp, cwp = args.calib_h // 16, args.calib_w // 16
            cs = chp * cwp
            for tv in (0.92, 0.55, 0.18):
                xs, es, ls = stem(torch.randn(1, 16, args.calib_h // 8, args.calib_w // 8), t_sin_vec(tv))
                samples.append([xs, es, ls, torch.randn(1, CTX, 1, TCTX)])
            dh = (DH // 6) * 2
            dt = DH - 2 * dh
            sr = torch.arange(0, dh, 2, dtype=torch.float32)[:dh // 2] / dh
            hf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
            seq = torch.arange(max(chp, cwp), dtype=torch.float32)
            et = torch.zeros(chp, cwp, dt // 2)
            eh = torch.outer(seq[:chp], hf)[:, None, :].expand(chp, cwp, -1)
            ew = torch.outer(seq[:cwp], hf)[None, :, :].expand(chp, cwp, -1)
            ang = torch.cat([et, eh, ew], dim=-1).reshape(cs, DH // 2).T.view(1, DH // 2, 1, cs)
            cos, sin = torch.cos(ang), torch.sin(ang)
            scales = {}
            for i in range(28):
                blk = DiTBlk(sd, i, args.qt).eval()
                st = []
                for sp in samples:
                    sp[0] = blk(sp[0], sp[1], sp[2], sp[3], cos, sin, st)
                for idx, nm in [(0, "fc1_in"), (1, "fc1_out"), (2, "fc2_in"), (3, "fc2_out")]:
                    scales[f"{i}_{nm}"] = max(pscale(x[idx]) for x in st)
                del blk, st
        vals = list(scales.values())
        print("Calib scales min/med/max:", round(min(vals), 5), round(float(np.median(vals)), 5), round(max(vals), 5), flush=True)
        json.dump({"h": args.h, "w": args.w, "s": s, "chunk": args.chunk, "qt": args.qt, "scales": scales}, open(os.path.join(args.out_dir, "dit_meta.json"), "w"))
        with torch.no_grad():
            str_ = torch.jit.trace(stem, (torch.randn(1, 16, args.h // 8, args.w // 8), torch.randn(1, D, 1, 1)))
            htr = torch.jit.trace(head, (torch.randn(1, D, 1, s), torch.randn(1, D, 1, 1), torch.randn(1, 3 * D, 1, 1)))
            ct.convert(str_, inputs=[ct.TensorType(name="x_lat", shape=(1, 16, args.h // 8, args.w // 8), dtype=np.float16), ct.TensorType(name="t_sin", shape=(1, D, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="x", dtype=np.float16), ct.TensorType(name="emb", dtype=np.float16), ct.TensorType(name="lora", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "dit_stem.mlpackage"))
            ct.convert(htr, inputs=[ct.TensorType(name="x", shape=(1, D, 1, s), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="lora", shape=(1, 3 * D, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="v_pred", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "dit_head.mlpackage"))
        del stem, head, str_, htr, samples
        gc.collect()
    else:
        assert args.meta_in, "--meta-in required for --mode chunks"
        scales = json.load(open(args.meta_in))["scales"]
    if args.mode in ("all", "chunks"):
        end_b = min(28, args.end)
        for start in range(args.start, end_b, args.chunk):
            export_chunk(sd, list(range(start, min(end_b, start + args.chunk))), scales, args.out_dir, s, args.qt)
    print("Exported:", sorted(os.listdir(args.out_dir)), flush=True)
