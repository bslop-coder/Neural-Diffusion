import argparse, py_compile
import torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import convert_dit as cd

rec = [{"sa": 0.0, "ca": 0.0, "mlp": 0.0, "h2m": 0.0, "h2q": 0.0, "a1m": 0.0, "a1q": 0.0, "res": 0.0} for _ in range(28)]
locs = [(-1, -1)] * 28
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
    if stats is not None:
        r["h2q"] = max(r["h2q"], cd.pscale(h2) * 127.0)
        r["a1q"] = max(r["a1q"], cd.pscale(a1) * 127.0)
        stats.append((xn, h1, a1, h2))
    return y

cd.DiTBlk.__init__ = init_w
cd.DiTBlk.forward = fwd_w
ap = argparse.ArgumentParser()
ap.add_argument("--t5-tok", required=True)
args = ap.parse_args()
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
cd.calibrate_real(sd, args.t5_tok, 32, 32, 16.0, 0.0)
print("BLK   RES(k16)    RES(x16)     SA_D     CA_D    MLP_D   H2_MAX    H2_Q   A1_MAX    A1_Q  LOC(ch,tok)")
for i, r in enumerate(rec):
    print(f"{i:02d}  {r['res']:10.1f}  {r['res']*16:10.1f}  {r['sa']:7.1f}  {r['ca']:7.1f}  {r['mlp']:7.1f}  {r['h2m']:7.1f}  {r['h2q']:6.1f}  {r['a1m']:7.1f}  {r['a1q']:6.1f}  {locs[i]}")
