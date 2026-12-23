import argparse, os, sys
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd

def dir_mb(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for fn in fs:
            tot += os.path.getsize(os.path.join(r, fn))
    return tot / 1_048_576.0

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="build/mf_bench")
args = ap.parse_args()
d1 = os.path.join(args.out_dir, "t1")
d2 = os.path.join(args.out_dir, "t2")
os.makedirs(d1, exist_ok=True)
os.makedirs(d2, exist_ok=True)
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
scales = {"0_fc1_in": 0.05, "0_fc1_out": 0.1, "0_fc2_in": 0.05, "0_fc2_out": 0.05}
cd.export_chunk(sd, [0], scales, d1, 1024, 256, 16.0, None, None, (), qt_ca=512)
cd.export_chunk(sd, [0], scales, d2, 4096, 128, 16.0, None, None, (), qt_ca=512)
p1 = os.path.join(d1, "dit_b00_00.mlpackage")
p2 = os.path.join(d2, "dit_b00_00.mlpackage")
out = os.path.join(args.out_dir, "mf_b00.mlpackage")
desc = MultiFunctionDescriptor()
desc.add_function(p1, "main", "s1024")
desc.add_function(p2, "main", "s4096")
desc.default_function_name = "s1024"
save_multifunction(desc, out)
print(f"SIZE s1024={dir_mb(p1):.2f}MB s4096={dir_mb(p2):.2f}MB mf={dir_mb(out):.2f}MB", flush=True)
