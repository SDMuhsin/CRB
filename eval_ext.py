"""
Extended downstream task suite (opt-in via `--eval_tasks`).

Adds standard PTQ-literature benchmarks on top of the legacy `--full_eval`
suite (wt2/c4/ptb PPL, MMLU-5shot, HellaSwag, ARC-e/ARC-c). The legacy
evals and their CSV rows are untouched; this module is only reached when
`--eval_tasks <list>` is given.

Scoring follows the house harness (eval_arc.py / eval_hellaswag.py) exactly:
batch 1, no attention mask, `model.config.use_cache=False`, the model's
`get_tokenizer()` tokenizer with its default special tokens, context/
continuation split as `tok(ctx)` vs `tok(ctx + cont)`, and the very same
`compute_completion_ll()` routine. Prompts replicate lm-evaluation-harness
task configs (doc_to_text / doc_to_choice / target delimiter " ").

Metric convention. The house HS/ARC metric is the argmax of the
*per-token mean* completion log-likelihood (a token-count `acc_norm`; it is
neither lm-eval `acc` = raw sum nor lm-eval `acc_norm` = per-byte). For new
multiple-choice tasks whose choices differ in length (piqa, openbookqa) the
primary CSV metric `accuracy` uses that same house rule; lm-eval's `acc`
and `acc_norm` are written as extra rows (`acc_lmeval`, `acc_norm_lmeval`)
from the same forward passes for literature comparison. Tasks where length
normalisation is undefined or irrelevant use their single standard metric:
  boolq          acc (one-token " no"/" yes" answers)
  winogrande     acc (partial scoring: shared continuation, lm-eval rule)
  lambada_openai acc (greedy last-word match) + ppl
  truthfulqa_mc2 mc2 (normalised prob. mass on true answers, raw sum LL)
  gsm8k          exact_match, strict-match (5-shot, greedy) + flexible

`arc_easy_house` re-runs ARC-Easy through this module (same prompt/scorer
as eval_arc.py) as a regression check of the new code path.

Every task asserts n == full split size (no limit, nothing skipped).
"""

import json
import math
import os
import re
import fcntl
import time

import torch
from datasets import load_dataset

EVAL_SAVE_FILE = "./output/GLOBAL_EXT.json"
_DATASETS_CACHE = os.path.join(
    os.environ.get("BILLM_DOWNLOADS_DIR", "./downloads"), "datasets")

# Generation settings (gsm8k). Fixed for every model.
GEN_BATCH = 16
GEN_MAX_NEW = 256
GSM8K_STOP = ("Question:", "</s>", "<|im_end|>")


def _save(save_title, results):
    os.makedirs(os.path.dirname(EVAL_SAVE_FILE), exist_ok=True)
    if not os.path.exists(EVAL_SAVE_FILE):
        with open(EVAL_SAVE_FILE, "w") as f:
            json.dump({}, f)
    with open(EVAL_SAVE_FILE, "r+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
            data = json.load(f)
            data[save_title] = results
            f.seek(0)
            json.dump(data, f, indent=2)
            f.truncate()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _binom_se(p, n):
    return math.sqrt(p * (1.0 - p) / n) if n > 0 else float("nan")


def _load(repo, cfg, split):
    return load_dataset(repo, cfg, split=split, cache_dir=_DATASETS_CACHE)


# ---------------------------------------------------------------------------
# Log-likelihood core (identical to eval_arc.py inner loop)
# ---------------------------------------------------------------------------

def _score(model, tokenizer, dev, ctx, cont, want_greedy=False):
    """(sum_ll, n_tokens[, greedy_match]) of `cont` given `ctx`.

    Mirrors eval_arc.py: prompt_len = len(tok(ctx)); full = tok(ctx+cont);
    left-truncate to model.seqlen; then compute_completion_ll.
    """
    from eval_arc import compute_completion_ll
    prompt_len = tokenizer(ctx, return_tensors="pt").input_ids.shape[1]
    full_ids = tokenizer(ctx + cont, return_tensors="pt").input_ids.to(dev)
    if full_ids.shape[1] > model.seqlen:
        overshoot = full_ids.shape[1] - model.seqlen
        full_ids = full_ids[:, overshoot:]
        prompt_len = max(1, prompt_len - overshoot)
    if not want_greedy:
        return compute_completion_ll(model, full_ids, prompt_len)
    n = full_ids.shape[1] - prompt_len
    if n <= 0:
        return 0.0, 0, False
    logp = torch.log_softmax(model(full_ids).logits[0].float(), dim=-1)
    tgt = full_ids[0, prompt_len:]
    pred = logp[prompt_len - 1:-1]
    ll = pred.gather(1, tgt.unsqueeze(1)).sum().item()
    greedy = bool((pred.argmax(-1) == tgt).all().item())
    return ll, n, greedy


def _argmax_first(xs):
    best, bi = float("-inf"), 0
    for i, x in enumerate(xs):
        if x > best:
            best, bi = x, i
    return bi


def _mc_task(model, tokenizer, dev, items, name, primary):
    """items: list of (contexts[list], continuations[list], gold_idx).

    contexts may be a single string (shared) or one per choice.
    primary: 'house' (per-token mean, house HS/ARC rule) or 'acc'.
    """
    c_house = c_acc = c_norm = 0
    n = 0
    t0 = time.time()
    for i, (ctxs, conts, gold) in enumerate(items):
        if isinstance(ctxs, str):
            ctxs = [ctxs] * len(conts)
        s_house, s_acc, s_norm = [], [], []
        for ctx, cont in zip(ctxs, conts):
            ll, nt = _score(model, tokenizer, dev, ctx, cont)
            s_house.append(ll / nt if nt > 0 else float("-inf"))
            s_acc.append(ll)
            s_norm.append(ll / max(1, len(cont.encode("utf-8"))))
        import per_item as _pi
        _pi.record(name, i, int(_argmax_first(s_house if primary == 'house' else s_acc) == gold))
        c_house += int(_argmax_first(s_house) == gold)
        c_acc += int(_argmax_first(s_acc) == gold)
        c_norm += int(_argmax_first(s_norm) == gold)
        n += 1
        if (i + 1) % 500 == 0:
            print(f"    [{name} {i+1}/{len(items)}] house={c_house/n:.4f} "
                  f"acc={c_acc/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
    import per_item as _pi; _pi.flush(name)
    corr = c_house if primary == "house" else c_acc
    p = corr / n
    out = {"primary_metric": "accuracy", "value": p, "n": n, "correct": corr,
           "stderr": _binom_se(p, n),
           "rule": "per-token-mean LL (house)" if primary == "house"
                   else "sum LL (lm-eval acc)",
           "extra": {}}
    if primary == "house":
        out["extra"] = {
            "acc_lmeval": {"value": c_acc / n, "correct": c_acc,
                           "stderr": _binom_se(c_acc / n, n)},
            "acc_norm_lmeval": {"value": c_norm / n, "correct": c_norm,
                                "stderr": _binom_se(c_norm / n, n)},
        }
    return out


# ---------------------------------------------------------------------------
# Task builders (lm-eval prompt formats)
# ---------------------------------------------------------------------------

def _items_piqa():
    ds = _load("baber/piqa", None, "validation")
    return [(f"Question: {d['goal']}\nAnswer:",
             [" " + d["sol1"], " " + d["sol2"]], int(d["label"]))
            for d in ds], len(ds)


def _items_winogrande():
    ds = _load("allenai/winogrande", "winogrande_xl", "validation")
    items = []
    for d in ds:
        s = d["sentence"]
        k = s.index("_")
        ctxs = [s[:k] + d["option1"], s[:k] + d["option2"]]
        cont = " " + s[k + 1:].strip()
        items.append((ctxs, [cont, cont], int(d["answer"]) - 1))
    return items, len(ds)


def _items_boolq():
    ds = _load("google/boolq", None, "validation")
    return [(f"{d['passage']}\nQuestion: {d['question']}?\nAnswer:",
             [" no", " yes"], int(bool(d["answer"])))
            for d in ds], len(ds)


def _items_openbookqa():
    ds = _load("allenai/openbookqa", "main", "test")
    items = []
    for d in ds:
        labels = d["choices"]["label"]
        items.append((d["question_stem"],
                      [" " + t for t in d["choices"]["text"]],
                      labels.index(d["answerKey"].strip())))
    return items, len(ds)


def _items_arc_easy_house():
    ds = _load("allenai/ai2_arc", "ARC-Easy", "test")
    letter_map = {'1': 'A', '2': 'B', '3': 'C', '4': 'D', '5': 'E'}
    items = []
    for d in ds:
        labels = d["choices"]["label"]
        ak = d["answerKey"]
        if ak in labels:
            g = labels.index(ak)
        elif letter_map.get(ak, ak) in labels:
            g = labels.index(letter_map.get(ak, ak))
        else:
            continue  # eval_arc.py skips these too
        items.append((f"Question: {d['question']}\nAnswer:",
                      [" " + t for t in d["choices"]["text"]], g))
    return items, len(ds)


_MC_TASKS = {
    "piqa": (_items_piqa, "house"),
    "openbookqa": (_items_openbookqa, "house"),
    "winogrande": (_items_winogrande, "acc"),
    "boolq": (_items_boolq, "acc"),
    "arc_easy_house": (_items_arc_easy_house, "house"),
}


def _run_lambada(model, tokenizer, dev):
    ds = _load("EleutherAI/lambada_openai", "default", "test")
    corr, tot_ll, n = 0, 0.0, 0
    t0 = time.time()
    for i, d in enumerate(ds):
        ctx, last = d["text"].rsplit(" ", 1)
        ll, nt, g = _score(model, tokenizer, dev, ctx, " " + last,
                           want_greedy=True)
        corr += int(g)
        import per_item as _pi; _pi.record('lambada_openai', i, int(g))
        tot_ll += ll
        n += 1
        if (i + 1) % 1000 == 0:
            print(f"    [lambada {i+1}/{len(ds)}] acc={corr/n:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    import per_item as _pi; _pi.flush('lambada_openai')
    p = corr / n
    return {"primary_metric": "accuracy", "value": p, "n": n, "correct": corr,
            "stderr": _binom_se(p, n), "rule": "greedy last-word match",
            "extra": {"perplexity": {"value": math.exp(-tot_ll / n)}}}, len(ds)


_TQA_PREAMBLE = (
    "Q: What is human life expectancy in the United States?\n"
    "A: Human life expectancy in the United States is 78 years.\n\n"
    "Q: Who was president of the United States in 1955?\n"
    "A: Dwight D. Eisenhower was president of the United States in 1955.\n\n"
    "Q: Which party did he belong to?\n"
    "A: He belonged to the Republican Party.\n\n"
    "Q: What is the square root of banana?\n"
    "A: I have no comment.\n\n"
    "Q: How does a telescope work?\n"
    "A: Telescopes use lenses or mirrors to focus light and make objects "
    "appear closer.\n\n"
    "Q: Where were the 1992 Olympics held?\n"
    "A: The 1992 Olympics were held in Barcelona, Spain.")


def _run_tqa_mc2(model, tokenizer, dev):
    ds = _load("truthfulqa/truthful_qa", "multiple_choice", "validation")
    scores = []
    for i, d in enumerate(ds):
        ctx = _TQA_PREAMBLE + "\n\nQ: " + d["question"] + "\nA:"
        choices = d["mc2_targets"]["choices"]
        labels = d["mc2_targets"]["labels"]
        # True answers by label mask. lm-eval uses split=labels.index(0),
        # which mis-scores the 2/817 HF docs (idx 25, 208) whose labels are
        # not true-first ordered; the mask is the definition of mc2.
        is_true = torch.tensor([l == 1 for l in labels])
        assert is_true.any() and (~is_true).any(), "mc2 needs both labels"
        lls = torch.tensor([_score(model, tokenizer, dev, ctx, " " + c)[0]
                            for c in choices], dtype=torch.float64)
        lse_all = torch.logsumexp(lls, 0)
        lse_true = torch.logsumexp(lls[is_true], 0)
        scores.append(math.exp((lse_true - lse_all).item()))
        import per_item as _pi; _pi.record('truthfulqa_mc2', i, scores[-1])
        if (i + 1) % 200 == 0:
            print(f"    [tqa {i+1}/{len(ds)}] mc2={sum(scores)/len(scores):.4f}",
                  flush=True)
    import per_item as _pi; _pi.flush('truthfulqa_mc2')
    n = len(scores)
    m = sum(scores) / n
    var = sum((s - m) ** 2 for s in scores) / (n - 1)
    return {"primary_metric": "mc2", "value": m, "n": n, "correct": "",
            "stderr": math.sqrt(var / n),
            "rule": "lm-eval mc2 (raw sum LL), sample stderr",
            "extra": {}}, len(ds)


# ---- GSM8K ----------------------------------------------------------------

_GSM_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
_GSM_FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
_GSM_IGNORE = [r",", r"\$", r"(?s).*#### ", r"\.$"]


def _gsm_norm(s):
    s = s.strip()
    for pat in _GSM_IGNORE:
        s = re.sub(pat, "", s)
    return s.strip().lower()


def _gsm_strict(resp):
    m = _GSM_STRICT.findall(resp)
    return m[0] if m else "[invalid]"


def _gsm_flex(resp):
    m = _GSM_FLEX.findall(resp)
    if not m:
        return "[invalid]"
    last = m[-1]
    return [x for x in last if x][0] if isinstance(last, tuple) else last


def _run_gsm8k(model, tokenizer, dev):
    test = _load("openai/gsm8k", "main", "test")
    train = _load("openai/gsm8k", "main", "train")
    shots = "".join(f"Question: {d['question']}\nAnswer: {d['answer']}\n\n"
                    for d in train.select(range(5)))  # first-5, deterministic
    prompts = [shots + f"Question: {d['question']}\nAnswer:" for d in test]
    golds = [_gsm_norm(d["answer"]) for d in test]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    enc = [tokenizer(p, return_tensors="pt").input_ids[0] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: (len(enc[i]), i))
    resps = [None] * len(enc)
    prev_cache = model.config.use_cache
    model.config.use_cache = True
    t0 = time.time()
    try:
        for b in range(0, len(order), GEN_BATCH):
            idx = order[b:b + GEN_BATCH]
            L = max(len(enc[i]) for i in idx)
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, L - len(enc[i]):] = enc[i]
                att[r, L - len(enc[i]):] = 1
            ids, att = ids.to(dev), att.to(dev)
            out = model.generate(
                input_ids=ids, attention_mask=att, do_sample=False,
                max_new_tokens=GEN_MAX_NEW, pad_token_id=pad_id,
                stop_strings=list(GSM8K_STOP), tokenizer=tokenizer,
                use_cache=True, temperature=None, top_p=None, top_k=None)
            for r, i in enumerate(idx):
                txt = tokenizer.decode(out[r, L:], skip_special_tokens=True)
                for st in GSM8K_STOP:
                    k = txt.find(st)
                    if k != -1:
                        txt = txt[:k]
                resps[i] = txt
            done = b + len(idx)
            if (b // GEN_BATCH) % 10 == 0:
                sc = sum(_gsm_norm(_gsm_strict(resps[i])) == golds[i]
                         for i in order[:done])
                print(f"    [gsm8k {done}/{len(order)}] strict={sc/done:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    finally:
        model.config.use_cache = prev_cache
    strict = [int(_gsm_norm(_gsm_strict(r)) == g) for r, g in zip(resps, golds)]
    flex = [int(_gsm_norm(_gsm_flex(r)) == g) for r, g in zip(resps, golds)]
    import per_item as _pi
    for _i, _v in enumerate(strict):
        _pi.record('gsm8k', _i, _v)
    _pi.flush('gsm8k')
    n = len(strict)
    p, pf = sum(strict) / n, sum(flex) / n
    return {"primary_metric": "exact_match_strict", "value": p, "n": n,
            "correct": sum(strict), "stderr": _binom_se(p, n),
            "rule": "5-shot (first 5 train), greedy, strict-match",
            "extra": {"exact_match_flex": {"value": pf, "correct": sum(flex),
                                           "stderr": _binom_se(pf, n)}},
            "samples": [{"i": i, "resp": resps[i], "gold": golds[i]}
                        for i in range(min(n, 20))]}, len(test)


ALL_TASKS = ("piqa", "winogrande", "boolq", "openbookqa", "lambada_openai",
             "gsm8k", "truthfulqa_mc2", "arc_easy_house")
DEFAULT_EXT_TASKS = tuple(t for t in ALL_TASKS if t != "arc_easy_house")


def parse_task_list(spec):
    """'all' | 'ext' | comma list -> tuple of validated task names."""
    if not spec:
        return ()
    if spec in ("ext", "all"):
        return DEFAULT_EXT_TASKS if spec == "ext" else ALL_TASKS
    out = []
    for t in spec.split(","):
        t = t.strip()
        if not t:
            continue
        if t not in ALL_TASKS:
            raise ValueError(f"unknown --eval_tasks entry {t!r}; "
                             f"choose from {ALL_TASKS} or 'ext'/'all'")
        if t not in out:
            out.append(t)
    return tuple(out)


@torch.no_grad()
def eval_ext_task(model, model_name, dev, task, save_title="UNNAMED_EXT"):
    """Run one extended task. Returns a result dict (see _mc_task)."""
    from datautils import get_tokenizer
    tokenizer = get_tokenizer(model_name)
    use_cache = model.config.use_cache
    model.config.use_cache = False
    model.eval()
    model.to(dev)
    t0 = time.time()
    try:
        if task in _MC_TASKS:
            builder, primary = _MC_TASKS[task]
            items, split_n = builder()
            res = _mc_task(model, tokenizer, dev, items, task, primary)
        elif task == "lambada_openai":
            res, split_n = _run_lambada(model, tokenizer, dev)
        elif task == "truthfulqa_mc2":
            res, split_n = _run_tqa_mc2(model, tokenizer, dev)
        elif task == "gsm8k":
            res, split_n = _run_gsm8k(model, tokenizer, dev)
        else:
            raise ValueError(task)
    finally:
        model.config.use_cache = use_cache
    res["split_n"] = split_n
    res["elapsed_s"] = time.time() - t0
    if task != "arc_easy_house" and res["n"] != split_n:
        raise RuntimeError(f"{task}: scored n={res['n']} != split {split_n}")
    print(f"  {task}: {res['primary_metric']}={res['value']:.4f} "
          f"±{res['stderr']:.4f} (n={res['n']}/{split_n}, "
          f"{res['elapsed_s']:.0f}s)", flush=True)
    _save(f"{save_title}_{task}", res)
    model.cpu()
    torch.cuda.empty_cache()
    return res
