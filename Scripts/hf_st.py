import json, struct, time, urllib.request
import torch

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8}

def range_get(url, start, end):
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "nakli"})
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            assert len(b) == end - start + 1, (len(b), end - start + 1)
            return b
        except Exception:
            if att == 3: raise
            time.sleep(2 ** att)

class RemoteST:
    def __init__(self, url):
        self.url = url
        hlen = struct.unpack("<Q", range_get(url, 0, 7))[0]
        hdr = json.loads(range_get(url, 8, 8 + hlen - 1).decode("utf-8"))
        self.base = 8 + hlen
        self.meta = {k: v for k, v in hdr.items() if k != "__metadata__"}
    def keys(self): return list(self.meta.keys())
    def info(self, k): return self.meta[k]
    def get(self, k, dtype=torch.float32):
        inf = self.meta[k]; a, b = inf["data_offsets"]
        raw = bytearray(range_get(self.url, self.base + a, self.base + b - 1))
        t = torch.frombuffer(raw, dtype=DT[inf["dtype"]]).reshape(inf["shape"]).clone()
        return t.to(dtype) if dtype is not None else t

class ShardedST:
    def __init__(self, repo, prefix, index_name="diffusion_pytorch_model.safetensors.index.json"):
        idx_url = f"https://huggingface.co/{repo}/resolve/main/{prefix}/{index_name}"
        wm = json.loads(urllib.request.urlopen(idx_url, timeout=30).read())["weight_map"]
        self.wm = wm
        self.shards = {}
        for sh in sorted(set(wm.values())):
            self.shards[sh] = RemoteST(f"https://huggingface.co/{repo}/resolve/main/{prefix}/{sh}")
    def keys(self): return list(self.wm.keys())
    def info(self, k): return self.shards[self.wm[k]].info(k)
    def get(self, k, dtype=torch.float32): return self.shards[self.wm[k]].get(k, dtype=dtype)
