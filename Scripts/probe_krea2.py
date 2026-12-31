import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_st import RemoteST, ShardedST

REPO = "unsloth/Krea-2-Turbo"
def qstats(w):
    if w.ndim != 2 or min(w.shape) < 64: return None
    wf = w.float()
    std = wf.std().item() + 1e-12
    mx = wf.abs().max().item()
    sc8 = (wf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
    e8 = ((wf / sc8).round().clamp(-127, 127) * sc8 - wf).norm().item() / (wf.norm().item() + 1e-12)
    ws = wf[:256] if wf.shape[0] > 256 else wf
    o, ci = ws.shape
    g = ws.view(o, ci // 16, 16)
    lo, hi = g.amin(dim=2, keepdim=True), g.amax(dim=2, keepdim=True)
    step = ((hi - lo) / 15.0).clamp_min(1e-8)
    eu = (((g - lo) / step).round().clamp(0, 15) * step + lo - g).norm().item() / (g.norm().item() + 1e-12)
    return mx / std, e8 * 100.0, eu * 100.0

t0 = time.time()
st = ShardedST(REPO, "transformer")
other = sorted(k for k in st.keys() if not k.startswith("transformer_blocks."))
print("OTHER_KEYS", len(other))
for k in other:
    if "layerwise_blocks.1." in k or "refiner_blocks.1." in k: continue
    print(f"  {k} {st.info(k)['shape']} {st.info(k)['dtype']}")
b0 = sorted(k for k in st.keys() if k.startswith("transformer_blocks.0."))
print("BLK0_KEYS", len(b0))
for k in b0: print(f"  {k} {st.info(k)['shape']} {st.info(k)['dtype']}")
print("=== BLOCK QUANT PROBE (outlier_ratio | w8_rmse% | w4u_g16_rmse%) ===")
for bi in range(28):
    ks = sorted(k for k in st.keys() if k.startswith(f"transformer_blocks.{bi}.") and k.endswith(".weight"))
    row = []
    worst4, worst8, worstr = 0.0, 0.0, 0.0
    for k in ks:
        nm = k.split(f"transformer_blocks.{bi}.")[1].replace(".weight", "")
        if "norm" in nm: continue
        qs = qstats(st.get(k, torch.bfloat16))
        if qs is None: continue
        r, e8, e4 = qs
        worst4, worst8, worstr = max(worst4, e4), max(worst8, e8), max(worstr, r)
        row.append(f"{nm}:{r:.1f}/{e8:.2f}/{e4:.1f}")
    print(f"B{bi:02d} max_r={worstr:5.1f} w8={worst8:.2f}% w4u={worst4:4.1f}% | " + " ".join(row), flush=True)
te = RemoteST(f"https://huggingface.co/{REPO}/resolve/main/text_encoder/model.safetensors")
tks = te.keys()
vis = [k for k in tks if "visual" in k]
txt = [k for k in tks if "visual" not in k]
print(f"TE_TOTAL={len(tks)} VISUAL={len(vis)} TEXT={len(txt)}")
print("TE_TEXT_SAMPLE", sorted(txt)[:10], "...", sorted(txt)[-5:])
for k in ("language_model.layers.0.mlp.gate_proj.weight", "language_model.layers.17.mlp.down_proj.weight", "language_model.layers.35.self_attn.q_proj.weight"):
    hit = [x for x in txt if x.endswith(k.split("language_model.")[1])]
    if hit:
        qs = qstats(te.get(hit[0], torch.bfloat16))
        print(f"TE {hit[0]} {te.info(hit[0])['shape']} -> r={qs[0]:.1f} w8={qs[1]:.2f}% w4u={qs[2]:.1f}%")
print(f"PROBE DONE in {time.time()-t0:.1f}s")
