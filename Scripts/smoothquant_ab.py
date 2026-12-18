import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from anima_dit import AnimaDiT, RMSNorm

torch.set_num_threads(4)


def metrics(ref, tst):
    r, t = ref.float().flatten(), tst.float().flatten()
    nan, inf = int(torch.isnan(t).sum().item()), int(torch.isinf(t).sum().item())
    if nan or inf:
        return dict(cos=0.0, snr=-99.0, l2=99.0, mx=float("inf"), nan=nan, inf=inf)
    cos = float(F.cosine_similarity(r[None, :], t[None, :]).item())
    l2 = float((r - t).norm() / r.norm().clamp(min=1e-8))
    snr = float(20.0 * math.log10(max(1e-8, 1.0 / max(l2, 1e-8))))
    return dict(cos=cos, snr=snr, l2=l2, mx=float((r - t).abs().max().item()), nan=0, inf=0)


def q_targets(model):
    out = []
    for i, blk in enumerate(model.blocks):
        for pfx, mod in [(f"blocks.{i}.self_attn", blk.self_attn), (f"blocks.{i}.cross_attn", blk.cross_attn)]:
            for nm in ["q_proj", "k_proj", "v_proj", "output_proj"]:
                out.append((f"{pfx}.{nm}", getattr(mod, nm)))
        out.append((f"blocks.{i}.mlp.layer1", blk.mlp.layer1))
        out.append((f"blocks.{i}.mlp.layer2", blk.mlp.layer2))
    return out


class QLinear(nn.Module):
    def __init__(self, w, s_in, a_scale, dynamic_a8=False, w8_only=False):
        super().__init__()
        w_s = w * s_in[None, :]
        ws = w_s.abs().max(dim=1, keepdim=True).values.clamp(min=1e-6) / 127.0
        self.register_buffer("wq", (torch.clamp(torch.round(w_s / ws), -127, 127) * ws).half())
        self.register_buffer("inv_s", (1.0 / s_in).half())
        self.a_scale, self.dynamic_a8, self.w8_only = float(a_scale), dynamic_a8, w8_only

    def forward(self, x):
        xs = (x.float() * self.inv_s.float()).half()
        if self.w8_only:
            return F.linear(xs.float(), self.wq.float()).half().float()
        sc = (xs.abs().max(dim=-1, keepdim=True).values.float().clamp(min=1e-4) / 127.0) if self.dynamic_a8 else self.a_scale
        xq = (torch.clamp(torch.round(xs.float() / sc), -127, 127) * sc).half()
        return F.linear(xq.float(), self.wq.float()).half().float()


class HalfSim(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w.half().float())

    def forward(self, x):
        return F.linear(x.half().float(), self.w).half().float()


def set_module(root, path, mod):
    cur = root
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    setattr(cur, parts[-1], mod)


def build_quant_model(bf16_sd, k_res, act_max, alpha, dyn_l2=False, fp16_only=False):
    with torch.device("meta"):
        m = AnimaDiT().eval()
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.Linear):
            w = bf16_sd[f"{name}.weight"].float()
            if name == "x_embedder.proj.1" or name.endswith((".output_proj", ".mlp.layer2")):
                w = w / k_res
            if not fp16_only and name in act_max:
                am = act_max[name].clamp(min=1e-5)
                wc = w.abs().max(dim=0).values.clamp(min=1e-5)
                s = (am.pow(alpha) / wc.pow(1.0 - alpha)).clamp(min=1e-4, max=1e4) if alpha > 0 else torch.ones_like(am)
                a_sc = float((am / s).max().clamp(min=1e-5) / 127.0)
                set_module(m, name, QLinear(w, s, a_sc, dynamic_a8=(dyn_l2 and name.endswith(".mlp.layer2"))))
            else:
                set_module(m, name, HalfSim(w))
        elif isinstance(mod, RMSNorm):
            mod.weight = nn.Parameter(bf16_sd[f"{name}.weight"].float())
    return m


def run_euler(m, x0, ctx, steps=4, res_dtype=torch.float32, ln_eps=1e-6, ref_vs=None, tag=None):
    x = x0.clone()
    us = [1.0 - i / steps for i in range(steps + 1)]
    sigmas = [(3.0 * u) / (1.0 + 2.0 * u) if u > 0 else 0.0 for u in us]
    vs = []
    with torch.no_grad():
        for i in range(steps):
            v = m(x, torch.tensor([sigmas[i]], dtype=torch.float32), ctx, res_dtype=res_dtype, ln_eps=ln_eps)
            vs.append(v)
            if ref_vs is not None and tag is not None:
                st = metrics(ref_vs[i], v)
                print(f"  {tag} s{i} (t={sigmas[i]:.2f}) v_snr={st['snr']:5.2f}dB v_max={st['mx']:.3f}")
            x = x + (sigmas[i + 1] - sigmas[i]) * v
    return x, vs


def main():
    p = hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors")
    with safe_open(p, framework="pt", device="cpu") as f:
        ctx_rms = float(f.get_tensor("model.diffusion_model.llm_adapter.norm.weight").float().pow(2).mean().sqrt().item())
        with torch.device("meta"):
            ref = AnimaDiT().eval()
        ref.load_state_dict({k[22:]: f.get_tensor(k).float() for k in f.keys() if k.startswith("model.diffusion_model.") and not k.startswith("model.diffusion_model.llm_adapter.")}, strict=True, assign=True)
    act_max, hooks = {}, []
    for nm, mod in q_targets(ref):
        def mk_h(n):
            def fn(_m, inp, _out):
                v = inp[0].detach().abs().amax(dim=(0, 1))
                act_max[n] = v if n not in act_max else torch.maximum(act_max[n], v)
            return fn
        hooks.append(mod.register_forward_hook(mk_h(nm)))
    with torch.no_grad():
        for si in range(2):
            torch.manual_seed(si)
            run_euler(ref, torch.randn(1, 16, 1, 32, 32), F.pad(torch.randn(1, 64, 1024) * ctx_rms, (0, 0, 0, 448)), steps=4)
    for h in hooks:
        h.remove()
    torch.manual_seed(99)
    xt = torch.randn(1, 16, 1, 32, 32)
    ctx_t = F.pad(torch.randn(1, 64, 1024) * ctx_rms, (0, 0, 0, 448))
    with torch.no_grad():
        e_ref, ref_vs = run_euler(ref, xt, ctx_t, steps=4)
    print(f"Ref norms: xt={xt.norm():.2f} e_ref={e_ref.norm():.2f}")
    del ref
    gc.collect()
    with safe_open(p, framework="pt", device="cpu") as f:
        bf16_sd = {k[22:]: f.get_tensor(k) for k in f.keys() if k.startswith("model.diffusion_model.") and not k.startswith("model.diffusion_model.llm_adapter.")}
    for tag, al, w8o, hyb, pad in [("W8A16", 0.0, True, False, 1.0), ("SQ_st_1.25", 0.65, False, False, 1.25), ("Hybrid_st_W8A16", 0.65, False, True, 1.25)]:
        qm = build_quant_model(bf16_sd, 8.0, act_max, al, dyn_l2=False, fp16_only=False)
        for nm, mod in qm.named_modules():
            if isinstance(mod, QLinear):
                mod.a_scale *= pad
                if w8o or (hyb and (nm.endswith(".mlp.layer2") or nm.endswith(".output_proj"))):
                    mod.w8_only = True
        e_sq, _ = run_euler(qm, xt, ctx_t, steps=4, res_dtype=torch.float16, ln_eps=1e-6, ref_vs=ref_vs, tag=tag)
        st = metrics(e_ref, e_sq)
        print(f"4-step {tag:16s} cos={st['cos']:.5f} snr={st['snr']:5.2f}dB l2={st['l2']:.4f} max={st['mx']:.4f}")
        del qm
        gc.collect()


if __name__ == "__main__":
    main()
