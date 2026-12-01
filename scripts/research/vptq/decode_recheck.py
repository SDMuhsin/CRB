"""Offline decode check: packed VPTQ checkpoint -> upstream VQuantLinear.dequant() == saved dense wq (bitwise)."""
import os, sys, json, torch
sys.path.insert(0, "/path/to/CRB"); sys.path.insert(0, "/path/to/CRB/src")
import vptq_bridge as vb
from safetensors import safe_open
from run_tesseraq import get_model
M, D = sys.argv[1], sys.argv[2]
model = get_model(M)
n = vb.restore_packed(model, D)
rep = vb.vptq_bpw_report(model)
dense = vb.dequant_all(model, torch.device("cpu"))
bad = 0
for k, w in dense.items():
    with safe_open(os.path.join(D, f"{k}.wq.safetensors"), "pt", device="cpu") as f:
        if not torch.equal(f.get_tensor("wq"), w): bad += 1; print("MISMATCH", k)
print(f"DECODE-RECHECK {M}: {len(dense) - bad}/{len(dense)} linears restored-from-packed == saved wq (bitwise); bpw {rep['bpw']:.5f}", flush=True)
man = json.load(open(os.path.join(D, "manifest.json"))); print("manifest bpw", man["bpw"]["bpw"], "quant_time_s", man["quantization_time_s"])
