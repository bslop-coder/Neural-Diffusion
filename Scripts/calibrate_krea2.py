import gc, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_st import RemoteST, ShardedST
import convert_krea2_text as ct_

REPO = "unsloth/Krea-2-Turbo"
TAPS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
SLOTS = [("q", "attn.to_q"), ("k", "attn.to_k"), ("v", "attn.to_v"), ("g", "attn.to_gate"),
         ("o", "attn.to_out.0"), ("w1", "ff.gate"), ("w3", "ff.up"), ("w2", "ff.down")]
PROMPTS = [
    "A small dark cat walking down a narrow cracked street with brick buildings and a lamp post at dusk, cinematic photo.",
    "An anime girl with silver hair standing in a sunlit flower garden, soft bokeh, vibrant colors, highly detailed.",
]
PRE = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
SUF = "<|im_end|>\n<|im_start|>assistant\n"

def pscale(t, q=0.99995, floor=1e-4):
    a = np.abs(t.detach().float().cpu().numpy()).ravel()
    mx = float(a.max())
    k = min(len(a) - 1, max(0, int(math.floor(q * len(a)))))
    qv = float(np.partition(a, k)[k])
    return max(floor, qv / 127.0), mx, mx / max(qv, 1e-6)

def rms_w(x, w, eps, shift=0.0):
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + eps) * (w.view(1, -1, 1, 1) + shift)

def qkrms(x, w, h, eps, shift=0.0):
    s = x.shape[3]; xh = x.view(1, h, 128, s)
    return (xh * torch.rsqrt(xh.pow(2).mean(dim=2, keepdim=True) + eps) * (w.view(1, 1, 128, 1) + shift)).view(1, h * 128, 1, s)

def rope_half1d(s, theta=5000000.0):
    inv = 1.0 / (theta ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    ang = torch.outer(torch.arange(s, dtype=torch.float32), inv).T.view(1, 1, 64, s)
    return ang.cos(), ang.sin()

def rope3d_k2(hp, wp, tlen, theta=1000.0):
    s = hp * wp + tlen
    c = torch.ones(1, 1, 64, s); sn = torch.zeros(1, 1, 64, s)
    for off, d, fn in ((16, 48, lambda p: p // wp), (40, 48, lambda p: p % wp)):
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        pos = torch.tensor([fn(p) for p in range(hp * wp)], dtype=torch.float32)
        ang = torch.outer(pos, inv).T
        c[:, :, off:off + d // 2, :hp * wp] = ang.cos()
        sn[:, :, off:off + d // 2, :hp * wp] = ang.sin()
    return c, sn

def apply_interleaved(x, cos, sin, h):
    s = x.shape[3]; xh = x.view(1, h, 64, 2, s); x0, x1 = xh[:, :, :, 0], xh[:, :, :, 1]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=3).view(1, h * 128, 1, s)

def t_emb_vec(t_val):
    inv = torch.exp(-math.log(10000.0) * torch.arange(128, dtype=torch.float32) / 128.0) * float(t_val * 1000.0)
    return torch.cat([inv.cos(), inv.sin()]).view(1, 256, 1, 1)

def mm(x, w): return F.conv2d(x, w.view(w.shape[0], w.shape[1], 1, 1))

t0 = time.time(); torch.manual_seed(0); torch.set_grad_enabled(False)
tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer/tokenizer.json"))
te = RemoteST(f"https://huggingface.co/{REPO}/resolve/main/text_encoder/model.safetensors")
emb_tbl = te.get("language_model.embed_tokens.weight", torch.bfloat16)
pre_ids = tok.encode(PRE, add_special_tokens=False).ids
assert len(pre_ids) == 34, len(pre_ids)
t_states, t_lens = [], []
for pr in PROMPTS:
    ids = tok.encode(PRE + pr + SUF, add_special_tokens=False).ids
    t_states.append(emb_tbl[ids].float().T.view(1, 2560, 1, len(ids)))
    t_lens.append(len(ids))
del emb_tbl; gc.collect()
t_taps = [[None] * len(TAPS) for _ in PROMPTS]
tap_max = {}
for i in range(36):
    p = f"language_model.layers.{i}"
    n1 = te.get(f"{p}.input_layernorm.weight"); n2 = te.get(f"{p}.post_attention_layernorm.weight")
    wq, wk, wv, wo = te.get(f"{p}.self_attn.q_proj.weight"), te.get(f"{p}.self_attn.k_proj.weight"), te.get(f"{p}.self_attn.v_proj.weight"), te.get(f"{p}.self_attn.o_proj.weight")
    qn, kn = te.get(f"{p}.self_attn.q_norm.weight"), te.get(f"{p}.self_attn.k_norm.weight")
    w1, w3, w2 = te.get(f"{p}.mlp.gate_proj.weight"), te.get(f"{p}.mlp.up_proj.weight"), te.get(f"{p}.mlp.down_proj.weight")
    for pi in range(len(PROMPTS)):
        x = t_states[pi]; s = x.shape[3]; cos, sin = rope_half1d(s)
        xn = rms_w(x, n1, 1e-6)
        q = ct_.rope_half(qkrms(mm(xn, wq), qn, 32, 1e-6), cos, sin, 32).view(1, 8, 4, 128, s)
        k = ct_.rope_half(qkrms(mm(xn, wk), kn, 8, 1e-6), cos, sin, 8).view(1, 8, 1, 128, s).expand(1, 8, 4, 128, s).reshape(1, 32, 128, s)
        v = mm(xn, wv).view(1, 8, 1, 128, s).expand(1, 8, 4, 128, s).reshape(1, 32, 128, s)
        q = q.reshape(1, 32, 128, s)
        cm = torch.triu(torch.full((s, s), -1e4), diagonal=1).view(1, 1, s, s)
        sc = torch.matmul(q.permute(0, 1, 3, 2), k) * (128 ** -0.5) + cm
        ao = torch.matmul(torch.softmax(sc, dim=-1), v.permute(0, 1, 3, 2)).permute(0, 1, 3, 2).reshape(1, 4096, 1, s)
        x = x + mm(ao, wo); xn2 = rms_w(x, n2, 1e-6)
        x = x + mm(F.silu(mm(xn2, w1)) * mm(xn2, w3), w2)
        t_states[pi] = x
        if i in TAPS: t_taps[pi][TAPS.index(i)] = x[:, :, :, 34:]
    if i in TAPS:
        tap_max[str(i)] = round(max(t_taps[pi][TAPS.index(i)].abs().max().item() for pi in range(len(PROMPTS))), 1)
        print(f"TE tap {i:02d} max_abs={tap_max[str(i)]}", flush=True)
del te, t_states; gc.collect()
st = ShardedST(REPO, "transformer")
fm = ct_.TextFusionAndProj(st).eval()
ctxs = []
for pi in range(len(PROMPTS)):
    tl = t_lens[pi] - 34
    h = torch.zeros(12, 2560, 1, 256)
    for ti in range(12): h[ti, :, :, :tl] = t_taps[pi][ti][0]
    msk = torch.full((1, 1, 1, 256), -1e4); msk[:, :, :, :tl] = 0.0
    ctxs.append(fm(h, msk))
del fm, t_taps; gc.collect()
print(f"TXT_CTX max_abs={max(c.abs().max().item() for c in ctxs):.2f} t_lens={[l-34 for l in t_lens]}", flush=True)
tm = ct_.Krea2TMod(st).eval(); sm = ct_.Krea2Stem(st).eval()
hp, wp = 32, 32; imglen = hp * wp
cos3, sin3 = rope3d_k2(hp, wp, 256)
runs = [(0, 0.95), (0, 0.35), (1, 0.80), (1, 0.15)]
states, mods = [], []
for pi, tv in runs:
    x_img = sm(torch.randn(1, 64, 1, imglen))
    states.append(torch.cat([x_img, ctxs[pi]], dim=3))
    mods.append(tm(t_emb_vec(tv)))
del tm, sm, ctxs; gc.collect()
scales, blk_res_max, blk_clip = {}, {}, {}
for bi in range(28):
    p = f"transformer_blocks.{bi}"
    tbl = st.get(f"{p}.scale_shift_table").float()
    n1 = st.get(f"{p}.norm1.weight"); n2 = st.get(f"{p}.norm2.weight")
    qn = st.get(f"{p}.attn.norm_q.weight"); kn = st.get(f"{p}.attn.norm_k.weight")
    ws = {sn: st.get(f"{p}.{kn_}.weight") for sn, kn_ in SLOTS}
    ins = {sn: [] for sn, _ in SLOTS}; outs = {sn: [] for sn, _ in SLOTS}
    rmax = 0.0
    for si, x in enumerate(states):
        ps, sh, pg, qs, qsh, qg, _ = mods[si]
        ps = ps + tbl[0].view(1, 6144, 1, 1); sh = sh + tbl[1].view(1, 6144, 1, 1); pg = pg + tbl[2].view(1, 6144, 1, 1)
        qs = qs + tbl[3].view(1, 6144, 1, 1); qsh = qsh + tbl[4].view(1, 6144, 1, 1); qg = qg + tbl[5].view(1, 6144, 1, 1)
        s = x.shape[3]; qlen = imglen if bi == 27 else s
        xn = rms_w(x, n1, 1e-5, 1.0) * ps + sh
        qxn = xn[:, :, :, :qlen]
        for sn in ("q", "g"): ins[sn].append(qxn)
        for sn in ("k", "v"): ins[sn].append(xn)
        q = apply_interleaved(qkrms(mm(qxn, ws["q"]), qn, 48, 1e-5, 1.0), cos3[:, :, :, :qlen], sin3[:, :, :, :qlen], 48)
        k = apply_interleaved(qkrms(mm(xn, ws["k"]), kn, 12, 1e-5, 1.0), cos3, sin3, 12)
        v = mm(xn, ws["v"]); gt = mm(qxn, ws["g"])
        outs["q"].append(q); outs["k"].append(k); outs["v"].append(v); outs["g"].append(gt)
        qv = q.view(1, 48, 128, qlen)
        kv = k.view(1, 12, 1, 128, s).expand(1, 12, 4, 128, s).reshape(1, 48, 128, s)
        vv = v.view(1, 12, 1, 128, s).expand(1, 12, 4, 128, s).reshape(1, 48, 128, s)
        sc = torch.matmul(qv.permute(0, 1, 3, 2), kv) * (128 ** -0.5)
        ao = torch.matmul(torch.softmax(sc, dim=-1), vv.permute(0, 1, 3, 2)).permute(0, 1, 3, 2).reshape(1, 6144, 1, qlen)
        oin = ao * torch.sigmoid(gt); ins["o"].append(oin)
        oo = mm(oin, ws["o"]); outs["o"].append(oo)
        x = (x[:, :, :, :qlen] if bi == 27 else x) + pg * oo
        xn2 = rms_w(x, n2, 1e-5, 1.0) * qs + qsh
        ins["w1"].append(xn2); ins["w3"].append(xn2)
        h1, h3 = mm(xn2, ws["w1"]), mm(xn2, ws["w3"])
        outs["w1"].append(h1); outs["w3"].append(h3)
        h2in = F.silu(h1) * h3; ins["w2"].append(h2in)
        h2 = mm(h2in, ws["w2"]); outs["w2"].append(h2)
        x = x + qg * h2
        states[si] = x; rmax = max(rmax, x.abs().max().item())
    blk_res_max[str(bi)] = round(rmax, 1)
    maxc = 0.0; worst = ""
    for sn, _ in SLOTS:
        si_v, imx, icr = pscale(torch.cat(ins[sn], dim=3))
        so_v, omx, ocr = pscale(torch.cat(outs[sn], dim=3))
        scales[f"{bi}_{sn}_in"] = si_v; scales[f"{bi}_{sn}_out"] = so_v
        if max(icr, ocr) > maxc: maxc = max(icr, ocr); worst = f"{sn}({'i' if icr >= ocr else 'o'}:{imx if icr >= ocr else omx:.0f}/{maxc:.1f}x)"
    blk_clip[str(bi)] = round(maxc, 2)
    print(f"B{bi:02d} res={rmax:8.1f} worst_clip={maxc:5.1f}x ({worst})", flush=True)
    del ws, ins, outs; gc.collect()
gmax = max(blk_res_max.values())
k_res = 1.0 if gmax < 12000 else (4.0 if gmax < 48000 else (16.0 if gmax < 192000 else 64.0))
os.makedirs("out", exist_ok=True)
json.dump({"k_res": k_res, "global_res_max": gmax, "qwen_tap_max": tap_max, "blk_res_max": blk_res_max, "blk_clip": blk_clip, "scales": scales}, open("out/krea2_calib.json", "w"))
print(f"CALIB DONE in {time.time()-t0:.1f}s gmax={gmax:.1f} recommended k_res={k_res}", flush=True)
