import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from anima_dit import AnimaDiT

torch.set_num_threads(4)


def metrics(ref, tst):
    r, t = ref.float().flatten(), tst.float().flatten()
    nan = int(torch.isnan(t).sum().item())
    inf = int(torch.isinf(t).sum().item())
    if nan or inf:
        return dict(cos=0.0, snr=-99.0, l2=99.0, mx=float("inf"), nan=nan, inf=inf)
    diff = r - t
    cos = float(F.cosine_similarity(r[None, :], t[None, :]).item())
    l2 = float(diff.norm() / r.norm().clamp(min=1e-8))
    snr = float(20.0 * math.log10(max(1e-8, 1.0 / max(l2, 1e-8))))
    mx = float(diff.abs().max().item())
    return dict(cos=cos, snr=snr, l2=l2, mx=mx, nan=0, inf=0)


def q_targets(model):
    out = []
    for i, blk in enumerate(model.blocks):
        for pfx, mod in [
            (f"blocks.{i}.self_attn", blk.self_attn),
            (f"blocks.{i}.cross_attn", blk.cross_attn),
        ]:
            for nm in ["q_proj", "k_proj", "v_proj", "output_proj"]:
                out.append((f"{pfx}.{nm}", getattr(mod, nm)))
        out.append((f"blocks.{i}.mlp.layer1", blk.mlp.layer1))
        out.append((f"blocks.{i}.mlp.layer2", blk.mlp.layer2))
    return out


def fold_residual_scale(model, k):
    with torch.no_grad():
        model.x_embedder.proj[1].weight.div_(k)
        for blk in model.blocks:
            blk.self_attn.output_proj.weight.div_(k)
            blk.cross_attn.output_proj.weight.div_(k)
            blk.mlp.layer2.weight.div_(k)


class QLinear(nn.Module):
    def __init__(self, orig, s_in, a_scale, dynamic_a8=False):
        super().__init__()
        w = orig.weight.float()
        w_s = w * s_in[None, :]
        ws = w_s.abs().max(dim=1, keepdim=True).values.clamp(min=1e-6) / 127.0
        wq = torch.clamp(torch.round(w_s / ws), -127, 127) * ws
        self.register_buffer("wq", wq.half())
        self.register_buffer("inv_s", (1.0 / s_in).half())
        self.a_scale = float(a_scale)
        self.dynamic_a8 = dynamic_a8

    def forward(self, x):
        xs = (x.float() * self.inv_s.float()).half()
        if self.dynamic_a8:
            sc = (xs.abs().max(dim=-1, keepdim=True).values.float().clamp(min=1e-4) / 127.0)
            xq = (torch.clamp(torch.round(xs.float() / sc), -127, 127) * sc).half()
        else:
            xq = (torch.clamp(torch.round(xs.float() / self.a_scale), -127, 127) * self.a_scale).half()
        return F.linear(xq.float(), self.wq.float()).half()


def make_fp16_safe(model, k):
    m = copy.deepcopy(model).half()
    fold_residual_scale(m, k)
    return m
    torch.manual_seed(99)
    xt = torch.randn(1, 16, 1, 32, 32)
    ctx_t = F.pad(torch.randn(1, 64, 1024) * ctx_rms, (0, 0, 0, 448))
    tt = torch.tensor([0.6], dtype=torch.float32)
    with torch.no_grad():
        y_ref = ref(xt, tt, ctx_t)
        e_ref = run_euler(ref, xt, ctx_t, steps=4)
    cfgs = [
        ("FP16_unscaled", 1.0, 0.0, False, True),
        ("FP16_scaled", k_res, 0.0, False, True),
        ("Naive_W8A8", k_res, 0.0, False, False),
        ("SQ_a0.50", k_res, 0.50, False, False),
        ("SQ_a0.65", k_res, 0.65, False, False),
        ("SQ_a0.75", k_res, 0.75, False, False),
        ("SQ_a0.65_dynL2", k_res, 0.65, True, False),
    ]
    best = None
    for tag, kr, al, dl2, f16 in cfgs:
        qm = build_quant_model(ref, kr, act_max, al, dyn_l2=dl2, fp16_only=f16)
        with torch.no_grad():
            yt = qm(xt, tt, ctx_t, res_dtype=torch.float16, ln_eps=1e-5)
        st = metrics(y_ref, yt)
        print(f"1-step {tag:16s} cos={st['cos']:.5f} snr={st['snr']:5.2f}dB l2={st['l2']:.4f} max={st['mx']:.4f} nan={st['nan']} inf={st['inf']}")
        if tag == "SQ_a0.65":
            best = qm
    if best is not None:
        with torch.no_grad():
            e_sq = run_euler(best, xt, ctx_t, steps=4, res_dtype=torch.float16, ln_eps=1e-5)
        st = metrics(e_ref, e_sq)
        print(f"4-step Euler SQ_a0.65 cos={st['cos']:.5f} snr={st['snr']:5.2f}dB l2={st['l2']:.4f} max={st['mx']:.4f}")


if __name__ == "__main__":
    main()
