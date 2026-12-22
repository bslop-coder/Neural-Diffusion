import argparse, gc, os, sys, time
import torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd
import convert_text as ct_mod

rec = [{"sa": 0.0, "ca": 0.0, "mlp": 0.0, "h2m": 0.0, "h2q": 0.0, "a1m": 0.0, "a1q": 0.0, "res": 0.0} for _ in range(28)]
locs = [(-1, -1)] * 28
sbound = [1e9, 0.0]
orig_init = cd.DiTBlk.__init__

def init_w(self, *a, **kw):
    self._bi = a[1] if len(a) > 1 else kw["idx"]
    orig_init(self, *a, **kw)

def fwd_w(self, x, emb, lora, ctx, cos, sin, stats=None):
    xn, gt = self._mod(self.ms1, self.ms2, emb, lora, x)
    sd_ = gt * self.so(self._attn(self.sq(xn), self.sk(xn), self.sv(xn), self.sqn, self.skn, cos, sin))
    x = x + sd_
    xn, gt = self._mod(self.mc1, self.mc2, emb, lora, x)
    cd_ = gt * self.co(self._attn(self.cq(xn), self.ck(ctx), self.cv(ctx), self.cqn, self.ckn, None, None))
    x = x + cd_
    xn, gt = self._mod(self.mm1, self.mm2, emb, lora, x, self.inv_s1)
    h1 = self.fc1(xn)
    a1 = F.gelu(h1)
    h2 = self.fc2(a1)
    md_ = gt * h2
    y = x + md_
    r = rec[self._bi]
    r["sa"] = max(r["sa"], float(sd_.abs().max().item()))
    r["ca"] = max(r["ca"], float(cd_.abs().max().item()))
    r["mlp"] = max(r["mlp"], float(md_.abs().max().item()))
    r["h2m"] = max(r["h2m"], float(h2.abs().max().item()))
    r["a1m"] = max(r["a1m"], float(a1.abs().max().item()))
    fl = y.abs().reshape(cd.D, -1)
    ym = float(fl.max().item())
    if ym > r["res"]:
        r["res"] = ym
        am = int(fl.argmax().item())
        locs[self._bi] = (am // fl.shape[1], am % fl.shape[1])
    sc_ = [cd.pscale(t) for t in (xn, h1, a1, h2)]
    r["h2q"] = max(r["h2q"], sc_[3] * 127.0)
    r["a1q"] = max(r["a1q"], sc_[2] * 127.0)
    sbound[0] = min(sbound[0], min(sc_))
    sbound[1] = max(sbound[1], max(sc_))
    return y

def fast_q(self, x, c, s, mask):
    TT = self.T
    h = self.n1(x)
    q4 = ct_mod.rope_half(self.qn(self.q(h).view(1, 16, 128, TT)), c, s)
    k4 = ct_mod.rope_half(self.kn(self.k(h).view(1, 8, 128, TT)), c, s).repeat_interleave(2, dim=1)
    v4 = self.v(h).view(1, 8, 128, TT).repeat_interleave(2, dim=1)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=mask.view(1, 1, TT, TT).transpose(2, 3))
    x = x + self.o(out.transpose(2, 3).reshape(1, 2048, 1, TT))
    h = self.n2(x)
    return x + self.down(F.silu(self.gate(h)) * self.up(h))

def fast_a(self, x, ctx, c, s, k_mask):
    TT = self.T
    q4 = ct_mod.rope_half(self.qn(self.q(x).view(1, 16, 64, TT)), c, s)
    k4 = ct_mod.rope_half(self.kn(self.k(ctx).view(1, 16, 64, TT)), c, s)
    v4 = self.v(ctx).view(1, 16, 64, TT)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=k_mask.view(1, 1, 1, TT))
    return self.o(out.transpose(2, 3).reshape(1, 1024, 1, TT))

def fast_d(self, q, k, v, qn, kn, cos, sin):
    s_, tc_ = q.shape[3], k.shape[3]
    q4, k4, v4 = qn(q.view(1, cd.H, cd.DH, s_)), kn(k.view(1, cd.H, cd.DH, tc_)), v.view(1, cd.H, cd.DH, tc_)
    if cos is not None:
        q4, k4 = cd.rope4d(q4, cos, sin), cd.rope4d(k4, cos, sin)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3))
    return out.transpose(2, 3).reshape(1, cd.H * cd.DH, 1, s_)

ct_mod.Qwen3Blk.forward = fast_q
ct_mod.AdapterAttn.forward = fast_a
cd.DiTBlk._attn = fast_d
cd.DiTBlk.__init__ = init_w
cd.DiTBlk.forward = fwd_w
ap = argparse.ArgumentParser()
ap.add_argument("--t5-tok", required=True)
ap.add_argument("--h", type=int, default=1024)
ap.add_argument("--w", type=int, default=1024)
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--k-res", type=float, default=16.0)
args = ap.parse_args()
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
pr = "masterpiece, best quality, a cute anime girl with silver hair in a sunlit flower garden, detailed eyes, soft warm lighting"
T = 512
qtok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
ttok = Tokenizer.from_file(args.t5_tok)
qtok = qtok.compile() if not hasattr(qtok, "encode") and hasattr(qtok, "compile") else qtok
ttok = ttok.compile() if not hasattr(ttok, "encode") and hasattr(ttok, "compile") else ttok
with torch.no_grad():
    qsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"), device="cpu")
    qm = ct_mod.Qwen3Enc(qsd, 28, 1e-6, T).eval()
    qemb = qsd["model.embed_tokens.weight"].float()
    del qsd
    qc, qs = cd.rope1d(T, 128, 1_000_000.0)
    qids = qtok.encode(pr, add_special_tokens=False).ids[:T]
    qlen = max(1, len(qids))
    qx = qemb[torch.tensor(qids + [151643] * (T - len(qids)))].T.unsqueeze(0).unsqueeze(2)
    mask = torch.full((1, T, 1, T), -10000.0)
    for q in range(T):
        mask[0, :min(q + 1, qlen), 0, q] = 0.0
    qh = qm(qx, qc, qs, mask)
    del qm, qemb; gc.collect()
    am = ct_mod.LLMAdapterMod(sd, T, 6).eval()
    temb = sd["model.diffusion_model.llm_adapter.embed.weight"].float()
    tc, ts = cd.rope1d(T, 64, 10_000.0)
    tids = ttok.encode(pr).ids
    tids = (tids[:T - 1] + [1] if not tids or tids[-1] != 1 else tids)[:T]
    tlen = max(1, len(tids))
    te = temb[torch.tensor(tids + [0] * (T - len(tids)))].T.unsqueeze(0).unsqueeze(2)
    sa_m = torch.zeros(1, T, 1, 1); sa_m[:, tlen:, :, :] = -10000.0
    ca_m = torch.zeros(1, T, 1, 1); ca_m[:, qlen:, :, :] = -10000.0
    tv = torch.zeros(1, 1, 1, T); tv[:, :, :, :tlen] = 1.0
    ctx = am(qh, te, tc, ts, sa_m, ca_m, tv)
    del am, temb, qh; gc.collect()
    chp, cwp = args.h // 16, args.w // 16
    cs, dh = chp * cwp, (cd.DH // 6) * 2
    sr = torch.arange(0, dh, 2, dtype=torch.float32)[:dh // 2] / dh
    hf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
    seq = torch.arange(max(chp, cwp), dtype=torch.float32)
    ang = torch.cat([torch.zeros(chp, cwp, (cd.DH - 2 * dh) // 2), torch.outer(seq[:chp], hf)[:, None, :].expand(chp, cwp, -1), torch.outer(seq[:cwp], hf)[None, :, :].expand(chp, cwp, -1)], dim=-1).reshape(cs, cd.DH // 2).T.view(1, cd.DH // 2, 1, cs)
    cos, sin = torch.cos(ang), torch.sin(ang)
    torch.set_num_threads(os.cpu_count() or 4)
    stem, head = cd.DiTStem(sd, k_res=args.k_res).eval(), cd.DiTHead(sd, chp, cwp).eval()
    blks = [cd.DiTBlk(sd, i, 128 if cs >= 4096 else 256, k_res=args.k_res).eval() for i in range(28)]
    sigmas = [(3.0 * (args.steps - i) / args.steps) / (1.0 + 2.0 * (args.steps - i) / args.steps) for i in range(args.steps + 1)]
    torch.manual_seed(42)
    lat = torch.randn(1, 16, chp * 2, cwp * 2)
    for si in range(args.steps):
        t0 = time.time()
        x, emb, lora = stem(lat, cd.t_sin_vec(sigmas[si]))
        for b in blks:
            x = b(x, emb, lora, ctx, cos, sin, None)
        print(f"s{si+1}/{args.steps} sigma={sigmas[si]:.2f} res_max={max(r['res'] for r in rec):.1f} ({time.time()-t0:.1f}s)", flush=True)
        if si < args.steps - 1:
            lat = lat + (sigmas[si + 1] - sigmas[si]) * head(x, emb, lora)
print(f"DONE {args.h}x{args.w} k_res={args.k_res} MAX_RES={max(r['res'] for r in rec):.1f} scales_min={sbound[0]:.5f} max={sbound[1]:.5f}", flush=True)
print("BLK   RES(k)      RES(raw)     SA_D     CA_D    MLP_D   H2_MAX    H2_Q   A1_MAX    A1_Q  LOC(ch,tok)")
for i, r in enumerate(rec):
    print(f"{i:02d}  {r['res']:10.1f}  {r['res']*args.k_res:10.1f}  {r['sa']:7.1f}  {r['ca']:7.1f}  {r['mlp']:7.1f}  {r['h2m']:7.1f}  {r['h2q']:6.1f}  {r['a1m']:7.1f}  {r['a1q']:6.1f}  {locs[i]}")
