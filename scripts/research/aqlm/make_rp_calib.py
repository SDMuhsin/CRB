"""Build AQLM's default calibration set (upstream src/datautils.get_loaders('pajama', ...): random
RedPajama-1T-Sample doc with > seqlen tokens, random seqlen window, seed via upstream set_seed) for a
given model's tokenizer. Only the data SOURCE is swapped: the official HF repo is gone, so
load_dataset() inside upstream datautils is pointed at the verified mirror (liang2kl backup).
usage: make_rp_calib.py <model> <nsamples> <seqlen> <seed> <out.pt>"""
import glob, sys, torch, datasets
sys.path.insert(0, "/path/to/scratch/baselines2/temp/AQLM")
import src.datautils as du
MIRROR = sorted(glob.glob("/path/to/scratch/cache/downloads/datasets--liang2kl--RedPajama-Data-1T-Sample-Backup/"
                          "snapshots/*/data/*.parquet"))
def _load(name, *a, **k):
    assert name == "togethercomputer/RedPajama-Data-1T-Sample", name
    return datasets.load_dataset("parquet", data_files=MIRROR, split="train")
du.load_dataset = _load
model, n, L, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
data = du.get_loaders("pajama", nsamples=n, seed=seed, seqlen=L, model_path=model, use_fast_tokenizer=True)
assert len(data) == n and all(x.shape == (1, L) for x in data)
torch.save(data, out)
print("saved", out, len(data), data[0].shape, "first ids", data[0][0, :8].tolist())
