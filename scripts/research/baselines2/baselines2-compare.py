"""baselines2 table: FP16 / TQ / VPTQ / AQLM / QuIP# / new-default DOML (PV-tuning removed from scope by user) on the 4 archs, 11 tasks + PPL.
DOML W/T/L vs each new baseline: exact McNemar on per-item outputs (per_item.py recorder, all 11 tasks on both
sides; TruthfulQA-mc2 = paired t on per-item mc2 scores, as lane_cbdesign/p2/mcnemar.py); if a side lacks per-item
outputs, unpaired binomial sigma (W/L at two-sided p<.05). Missing cell = '-'.
usage: python baselines2-compare.py  (prints table + tally; writes baselines2-table.json)"""
import csv, json, math, os
L = "/path/to/scratch/logs/rerun"
P2 = "/path/to/scratch/lane_cbdesign/p2/test"
E = "/path/to/scratch/baselines2/logs/eval"
TASKS = [("mmlu", "mmlu", "accuracy", "mmlu_test"), ("hellaswag", "hellaswag", "accuracy", "hellaswag"),
         ("arc-easy", "arc-easy", "accuracy", "ARC-Easy_test"),
         ("arc-challenge", "arc-challenge", "accuracy", "ARC-Challenge_test"),
         ("piqa", "piqa", "accuracy", "piqa"), ("winogrande", "winogrande", "accuracy", "winogrande"),
         ("boolq", "boolq", "accuracy", "boolq"), ("openbookqa", "openbookqa", "accuracy", "openbookqa"),
         ("lambada_openai", "lambada_openai", "accuracy", "lambada_openai"),
         ("gsm8k", "gsm8k", "exact_match_strict", "gsm8k"), ("truthfulqa_mc2", "truthfulqa_mc2", "mc2", "truthfulqa_mc2")]
N = {"mmlu": 14042, "hellaswag": 10042, "arc-easy": 2376, "arc-challenge": 1172, "piqa": 1838, "winogrande": 1267,
     "boolq": 3270, "openbookqa": 500, "lambada_openai": 5153, "gsm8k": 1319, "truthfulqa_mc2": 817}
NEWB = ("AQLM", "QuIP#")
COLS = ("FP16", "TQ", "VPTQ") + NEWB + ("DOML",)
# (csv files, per-item json or None)
SRC = {
    "qwen4b": {"FP16": ([f"{L}/fp16-qwen4b-sup_eval.csv", f"{L}/ext-fp16-qwen4b_eval.csv"], None),
               "TQ": ([f"{P2}/tq-qwen_eval.csv"], f"{P2}/tq-qwen_items.json"),
               "VPTQ": ([f"{L}/vptq-qwen4b-quant_eval.csv", f"{L}/vptq-qwen4b-ext_eval.csv"], None),
               "DOML": ([f"{P2}/dp-qwen_eval.csv"], f"{P2}/dp-qwen_items.json")},
    "llama3b": {"FP16": ([f"{L}/fp16-llama3b_eval.csv", f"{L}/ext-fp16-llama3b_eval.csv"], None),
                "TQ": ([f"{P2}/tq-llama_eval.csv"], f"{P2}/tq-llama_items.json"),
                "VPTQ": ([f"{L}/vptq-llama3b-quant_eval.csv", f"{L}/vptq-llama3b-ext_eval.csv"], None),
                "DOML": ([f"{P2}/dp-llama_eval.csv"], f"{P2}/dp-llama_items.json")},
    "phi4": {"FP16": ([f"{L}/na-phi4-fp16-full_eval.csv", f"{L}/na-phi4-fp16-ext_eval.csv"], None),
             "TQ": ([f"{L}/na-phi4-tq-full_eval.csv", f"{L}/na-phi4-tq-ext_eval.csv"], None),
             "VPTQ": ([f"{L}/vptq-phi4-full24_eval.csv", f"{L}/vptq-phi4-ext24_eval.csv"], None),
             "DOML": ([f"{L}/dpr-phi4-eval.csv"], f"{L}/dpr-phi4-items.json")},
    "g3": {"FP16": ([f"{L}/na-g3-full-fp16_eval.csv", f"{L}/na-g3-ext-fp16_eval.csv"], None),
           "TQ": ([f"{L}/na-g3-full-tq_eval.csv", f"{L}/na-g3-ext-tq_eval.csv"], None),
           "VPTQ": ([f"{L}/vptq-g3-full24_eval.csv", f"{L}/vptq-g3-ext_eval.csv"], None),
           "DOML": ([f"{L}/dpr-g3-eval.csv"], f"{L}/dpr-g3-items.json")},
}
for m in SRC:
    for col, meth in (("AQLM", "aqlm"), ("QuIP#", "quip")):
        SRC[m][col] = ([f"{E}/{meth}-{m}-eval.csv"], f"{E}/{meth}-{m}-items.json")
BPW = {}  # filled from crb_bpw json files where present
for m, d in (("qwen4b", "qwen4b"), ("llama3b", "llama3b"), ("phi4", "phi4"), ("g3", "g3")):
    BPW[m] = {"TQ": 2.25, "VPTQ": {"qwen4b": 2.1644, "llama3b": 2.1621, "phi4": 2.1023, "g3": 2.1736}[m],
              "DOML": {"qwen4b": None, "llama3b": None, "phi4": 2.2347, "g3": 2.2457}[m], "FP16": 16.0}
    for col, p in (("AQLM", f"/path/to/scratch/baselines2/ckpt/aqlm/{d}-1x15g8/crb_bpw_aqlm-1x15g8.json"),
                   ("QuIP#", f"/path/to/scratch/baselines2/quip/{d}/crb_bpw.json")):
        if os.path.exists(p):
            BPW[m][col] = json.load(open(p))["bpw"]
DOML_BPW_FILE = "/path/to/scratch/baselines2/doml_bpw.json"   # honest k29 bpw of the Qwen/Llama dumps
if os.path.exists(DOML_BPW_FILE):
    for m, v in json.load(open(DOML_BPW_FILE)).items():
        BPW[m]["DOML"] = v


def load_csv(files):
    v, se = {}, {}
    for p in files:
        if not os.path.exists(p): continue
        for r in csv.DictReader(open(p)):
            k = (r["dataset"], r["metric"]); v[k] = float(r["value"])
            for kv in (r.get("notes") or "").split(";"):
                if kv.startswith("stderr="):
                    try: se[k] = float(kv[7:])
                    except ValueError: pass
    return v, se


def exact_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    mx = max(lp)
    return min(1.0, 2 * sum(math.exp(x - mx) for x in lp) * math.exp(mx))


tally = {b: {"W": 0, "T": 0, "L": 0} for b in NEWB}
per_arch = {}
out = {}
for m in SRC:
    V = {c: load_csv(SRC[m][c][0]) for c in COLS}
    I = {c: (json.load(open(SRC[m][c][1])) if SRC[m][c][1] and os.path.exists(SRC[m][c][1]) else None) for c in COLS}
    per_arch[m] = {b: {"W": 0, "T": 0, "L": 0} for b in NEWB}
    print(f"\n=== {m}")
    print(f"{'bpw':16s}" + "".join(f"{BPW[m][c]:9.4f}" if BPW[m].get(c) else f"{'-':>9s}" for c in COLS))
    print(f"{'task':16s}" + "".join(f"{c:>9s}" for c in COLS) + " | " + " | ".join(f"DOML-{b}: d p test call" for b in NEWB))
    rows = {}
    for lab, ds, met, pik in TASKS:
        vals = {c: V[c][0].get((ds, met)) for c in COLS}
        line = f"{lab:16s}" + "".join(f"{100*vals[c]:9.2f}" if vals[c] is not None else f"{'-':>9s}" for c in COLS)
        cells = []
        a = vals["DOML"]
        for b in NEWB:
            r = vals[b]
            if a is None or r is None: cells.append("-"); continue
            A = (I["DOML"] or {}).get(pik); R = (I[b] or {}).get(pik)
            if A and R and len(A) == len(R) == N[lab]:
                keys = list(A)
                if lab == "truthfulqa_mc2":
                    dd = [A[k] - R[k] for k in keys]; mu = sum(dd) / len(dd)
                    sd = math.sqrt(sum((x - mu) ** 2 for x in dd) / (len(dd) - 1)); t = mu / (sd / math.sqrt(len(dd)))
                    p = math.erfc(abs(t) / math.sqrt(2)); d = mu; test = f"t={t:+.2f}"
                else:
                    bb = sum(1 for k in keys if A[k] and not R[k]); cc = sum(1 for k in keys if R[k] and not A[k])
                    d = (bb - cc) / len(keys); p = exact_p(bb, cc); test = f"McN b={bb} c={cc}"
            else:
                d = a - r
                if lab == "truthfulqa_mc2":
                    s = math.sqrt(V["DOML"][1].get((ds, met), 0) ** 2 + V[b][1].get((ds, met), 0) ** 2)
                else:
                    s = math.sqrt(a * (1 - a) / N[lab] + r * (1 - r) / N[lab])
                z = d / s if s else 0.0; p = math.erfc(abs(z) / math.sqrt(2)); test = f"z={z:+.2f}"
            c = "T" if p >= 0.05 else ("W" if d > 0 else "L")
            tally[b][c] += 1; per_arch[m][b][c] += 1
            cells.append(f"{100*d:+6.2f} p={p:.2g} {test} {c}")
        rows[lab] = {c: vals[c] for c in COLS}
        print(line + " | " + " | ".join(cells))
    for ds in ("wikitext2", "c4", "ptb"):
        print(f"{'ppl '+ds:16s}" + "".join(f"{V[c][0][(ds,'perplexity')]:9.2f}" if (ds, 'perplexity') in V[c][0]
                                           else f"{'-':>9s}" for c in COLS))
        rows["ppl_" + ds] = {c: V[c][0].get((ds, "perplexity")) for c in COLS}
    print("DOML W/T/L vs " + "  ".join(f"{b}: {per_arch[m][b]['W']}/{per_arch[m][b]['T']}/{per_arch[m][b]['L']}" for b in NEWB))
    out[m] = rows
print("\nTALLY DOML vs (W/T/L over arch x task cells with both sides present):",
      {b: f"{t['W']}/{t['T']}/{t['L']}" for b, t in tally.items()})
json.dump({"tables": out, "bpw": BPW, "tally": tally, "per_arch": per_arch},
          open(f"{L}/baselines2-table.json", "w"), indent=1, default=str)
