"""K41 (lane J2) - global stage: K40 level KD + within-tier code moves.

K40 (fp32 shadow levels, exact fp8 STE forward, global KL to the FP teacher)
alternated with a PV-tuning-style DISCRETE code step after each level epoch.
Settings/rationale fixed a priori: /path/to/scratch/logs/rerun/
k41-rationale.txt.

Discrete step (no free knobs): per weight, among the DISTINCT real levels of
its own (row, group, tier) codebook, move to argmin g*(c-w) + 0.5*h*(c-w)^2
if < 0, where g = exact global KL gradient wrt W (mean over the train seqs)
and h = MC-Fisher diagonal (Gauss-Newton of KL wrt logits) = mean_n(G_n^2)/T,
G_n = dW of sum_t -log p_S(yhat_t), yhat_t ~ p_S. Tier (membership m,
salient bitmap s) is frozen; codes stay < n_real so the k29 rate cannot grow.
A code step is kept only if held-out KL decreases (else reverted).

Write-out: cb and the b0/b1 code planes replaced; m, s, meta byte-identical
(asserted); container unpack == live weights bitwise.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k40_global_cb_kd as K40  # noqa: E402  (sets sys.path for repo/src)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import dpk_unpack  # noqa: E402

K31 = K40.K31
FP8 = torch.float8_e4m3fn
SUBLAYER_NAMES = K40.SUBLAYER_NAMES


class CBLinearC(K40.CBLinear):
    """CBLinear + optional additive zero probe E (dL/dW collector)."""

    def __init__(self, sub):
        super().__init__(sub)
        self.E = None      # additive weight probe (dL/dW collector)
        self.P = None      # additive per-token output probe (dL/dy)
        self.Walt = None   # continuous override weight (line search)

    def forward(self, x):
        if self.Walt is not None:
            return F.linear(x, self.Walt)
        W = self.weight_bf16()
        if self.E is not None:
            W = W + self.E
        y = F.linear(x, W)
        if self.P is not None:
            y = y + self.P
        return y


def pack_plane(bits):
    """bool [R, C] -> uint32 [R, C/32], bit i of word w = column 32w+i."""
    R, C = bits.shape
    sh = torch.arange(32, dtype=torch.int64)
    w = (bits.view(R, C // 32, 32).to(torch.int64) << sh).sum(-1)
    return w.to(torch.int32).view(torch.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=None, help="default <src>-gkdc")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--nsamples", type=int, default=512)
    ap.add_argument("--n-heldout", type=int, default=32)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--epoch-steps", type=int, default=120,
                    help="level steps per epoch (480 train / batch 4)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--logit-chunk", type=int, default=512)
    ap.add_argument("--smoke-steps", type=int, default=None)
    ap.add_argument("--smoke-heldout", type=int, default=None)
    ap.add_argument("--smoke-codeseqs", type=int, default=None)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out) if args.out else src + "-gkdc"
    assert out != src
    K31.MODEL_NAME = K31.resolve_model(src, None)
    K31.set_layer_geometry(K31.MODEL_NAME)
    dev = torch.device(args.device)
    t0 = time.time()
    torch.manual_seed(0)
    print(f"K41: model={K31.MODEL_NAME} src={src}", flush=True)
    print("K41 config: " + json.dumps(vars(args)), flush=True)

    model, loader = K31.load_model_and_calib(dev, nsamples=args.nsamples)
    model.set_attn_implementation("sdpa")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dev)
    ids_all = torch.cat([b[0] for b in loader], 0)
    N, S = ids_all.shape
    n_tr = N - args.n_heldout
    H = model.config.hidden_size

    model.eval()
    h_t = torch.empty(N, S, H, dtype=torch.bfloat16).pin_memory()
    with torch.no_grad():
        for i in range(N):
            h_t[i] = model.model(input_ids=ids_all[i:i + 1].to(dev),
                                 use_cache=False).last_hidden_state[0].cpu()
    print(f"K41: teacher cached t={time.time() - t0:.0f}s", flush=True)

    qlin = {}
    src_part = {}
    for bi in range(K31.N_BLOCKS):
        blk = model.model.layers[bi]
        for name in SUBLAYER_NAMES:
            lname = f"model.layers.{bi}.{name}"
            sub = K31.SublayerCodebook(src, lname, device="cpu")
            parent = blk
            parts = name.split(".")
            for p_ in parts[:-1]:
                parent = getattr(parent, p_)
            lin = getattr(parent, parts[-1])
            assert lin.bias is None
            ql = CBLinearC(sub).to(dev)
            assert torch.equal(ql.weight_bf16().view(torch.int16).cpu(),
                               sub.wq.view(torch.int16)), lname
            setattr(parent, parts[-1], ql)
            qlin[lname] = ql
            src_part[lname] = (ql.pc // 4).cpu()      # tier, frozen
            del sub, lin
        torch.cuda.empty_cache()
    params = [q.delta for q in qlin.values()]
    print(f"K41: {len(qlin)} CBLinears t={time.time() - t0:.0f}s", flush=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})

    ho_idx = list(range(n_tr, N))
    if args.smoke_heldout:
        ho_idx = ho_idx[:args.smoke_heldout]

    def heldout_kl():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in ho_idx:
                tot += float(K40.seq_kl(model, ids_all[i:i + 1].to(dev),
                                        h_t[i].to(dev), args.logit_chunk,
                                        False))
        model.train()
        return tot / (len(ho_idx) * S)

    # ---------------- discrete code step (K-FAC target + GPTQ projection) ---
    PERCDAMP = 0.01           # inherited GPTQ convention (doml_group_refit)
    N_A = min(128, n_tr)      # = DOML build GPTQ calibration size
    N_LS = 32                 # line-search train seqs (0..31)
    in_key = {"self_attn.q_proj": "attn", "self_attn.k_proj": "attn",
              "self_attn.v_proj": "attn", "self_attn.o_proj": "o",
              "mlp.gate_proj": "mlp", "mlp.up_proj": "mlp",
              "mlp.down_proj": "down"}
    owners = {"attn": "self_attn.q_proj", "o": "self_attn.o_proj",
              "mlp": "mlp.gate_proj", "down": "mlp.down_proj"}
    if args.smoke_codeseqs:
        N_LS = min(args.smoke_codeseqs, n_tr)   # A keeps 128 (rank)

    def akey(ln):
        bi = ln.split(".")[2]
        return f"{bi}.{in_key[ln.split('.', 3)[3]]}"

    @torch.no_grad()
    def collect_A():
        """Input second moments A = E[x x^T] per distinct layer input."""
        accA, hooks = {}, []
        for ln, q in qlin.items():
            sub = ln.split(".", 3)[3]
            if owners[in_key[sub]] != sub:
                continue
            k = akey(ln)
            accA[k] = torch.zeros(q.C0, q.C0, dtype=torch.float32, device=dev)

            def _mk(k_):
                def _h(mod, inp):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    accA[k_].addmm_(x.t(), x)
                return _h
            hooks.append(q.register_forward_pre_hook(_mk(k)))
        model.eval()
        try:
            for i in range(N_A):
                model.model(input_ids=ids_all[i:i + 1].to(dev), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        out = {k: (v / (N_A * S)).cpu() for k, v in accA.items()}
        del accA
        torch.cuda.empty_cache()
        model.train()
        return out

    def collect_g_s():
        """g = exact dL/dW (token-mean KL, 480 train seqs; host fp32);
        s = MC output Fisher per row E_t[(d -log p(yhat)/dy_i)^2] (GPU)."""
        for p in params:
            p.requires_grad_(False)
        acc_g = {ln: torch.zeros(q.R, q.C0, dtype=torch.float32)
                 for ln, q in qlin.items()}
        acc_s = {ln: torch.zeros(q.R, dtype=torch.float32, device=dev)
                 for ln, q in qlin.items()}
        gen_s = torch.Generator(device=dev).manual_seed(1234)
        seqs = list(range(n_tr))
        if args.smoke_codeseqs:
            seqs = seqs[:args.smoke_codeseqs]
        lm_w = model.lm_head.weight
        model.train()
        # (1) KL gradient via additive zero probe E (flush every 4 seqs)
        for q in qlin.values():
            q.E = torch.zeros(q.R, q.C0, dtype=torch.bfloat16, device=dev,
                              requires_grad=True)
        for n_i, i in enumerate(seqs):
            l = K40.seq_kl(model, ids_all[i:i + 1].to(dev), h_t[i].to(dev),
                           args.logit_chunk, True) / S
            l.backward()
            if (n_i + 1) % 4 == 0 or n_i == len(seqs) - 1:
                for ln, q in qlin.items():
                    acc_g[ln].add_(q.E.grad.float().cpu())
                    q.E.grad = None
            if n_i % 80 == 0:
                print(f"K41:   g-pass {n_i}/{len(seqs)} "
                      f"t={time.time() - t0:.0f}s", flush=True)
        for q in qlin.values():
            q.E = None
        torch.cuda.empty_cache()
        # (2) output Fisher via per-token additive output probe P
        for q in qlin.values():
            q.P = torch.zeros(1, S, q.R, dtype=torch.bfloat16, device=dev,
                              requires_grad=True)
        for n_i, i in enumerate(seqs):
            hs = model.model(input_ids=ids_all[i:i + 1].to(dev),
                             use_cache=False).last_hidden_state[0]
            tot = 0.0
            for st in range(0, S, args.logit_chunk):
                a = hs[st:st + args.logit_chunk]
                with torch.no_grad():
                    pr = F.softmax(F.linear(a, lm_w).float(), -1)
                    y = torch.multinomial(pr, 1, generator=gen_s)[:, 0]
                    del pr

                def _ce(a_, y_):
                    return F.cross_entropy(F.linear(a_, lm_w).float(), y_,
                                           reduction="sum")
                tot = tot + torch.utils.checkpoint.checkpoint(
                    _ce, a, y, use_reentrant=False)
            tot.backward()
            for ln, q in qlin.items():
                acc_s[ln].add_(q.P.grad[0].float().pow(2).sum(0))
                q.P.grad = None
            if n_i % 80 == 0:
                print(f"K41:   s-pass {n_i}/{len(seqs)} "
                      f"t={time.time() - t0:.0f}s", flush=True)
        for q in qlin.values():
            q.P = None
        n = len(seqs)
        for ln in qlin:
            acc_g[ln].div_(n)
            acc_s[ln].div_(n * S)
        torch.cuda.empty_cache()
        for p in params:
            p.requires_grad_(True)
        return acc_g, acc_s

    def damped(A):
        A = A.to(dev).clone()
        dead = torch.diag(A) == 0
        A[dead, dead] = 1
        A.diagonal().add_(PERCDAMP * torch.mean(torch.diag(A)))
        return A

    def chol(A):
        """Cholesky with the build's GPTQ retry (+1e-3*mean diag)."""
        H = damped(A)
        for _ in range(10):
            try:
                return torch.linalg.cholesky(H)
            except torch._C._LinAlgError:
                H.diagonal().add_(1e-3 * torch.mean(torch.diag(H)))
        raise RuntimeError("cholesky failed after retries")

    def ls_loss():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(N_LS):
                tot += float(K40.seq_kl(model, ids_all[i:i + 1].to(dev),
                                        h_t[i].to(dev), args.logit_chunk,
                                        False))
        model.train()
        return tot / (N_LS * S)

    @torch.no_grad()
    def gptq_project(q, T, A):
        """Quantize target T [R,C0] onto each weight's own tier levels with
        GPTQ error feedback (Hinv upper Cholesky, blocksize 128)."""
        R, NG, gg, C0 = q.R, q.NG, q.g, q.C0
        lv = q.proj(q.master()).view(R, NG, 12)
        part = (q.pc.view(R, NG * gg)[:, :C0].long() // 4)       # [R,C0]
        tie = q.tie.view(R, NG, 12).long()
        L = chol(A)
        Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
        del L
        Wk = T.clone()
        newpc = torch.empty(R, C0, dtype=torch.long, device=dev)
        ar4 = torch.arange(4, device=dev)
        for b0 in range(0, C0, 128):
            b1 = min(b0 + 128, C0)
            Err = torch.zeros(R, b1 - b0, device=dev)
            for j in range(b0, b1):
                gj = j // gg
                slots = part[:, j:j + 1] * 4 + ar4                # [R,4]
                cand = lv[:, gj, :].gather(1, slots)
                valid = tie[:, gj, :].gather(1, slots) == ar4
                x = Wk[:, j:j + 1]
                dist = (cand - x).abs().masked_fill(~valid, float("inf"))
                k = dist.argmin(1, keepdim=True)
                qv = cand.gather(1, k)[:, 0]
                newpc[:, j] = slots.gather(1, k)[:, 0]
                err = (Wk[:, j] - qv) / Hinv[j, j]
                Wk[:, j + 1:b1] -= err.unsqueeze(1) * Hinv[j, j + 1:b1]
                Err[:, j - b0] = err
            Wk[:, b1:] -= Err @ Hinv[b0:b1, b1:]
        return newpc

    def code_step():
        A_all = collect_A()
        print(f"K41:   A collected ({len(A_all)}) t={time.time() - t0:.0f}s",
              flush=True)
        with torch.enable_grad():
            acc_g, acc_s = collect_g_s()
        # per-layer K-FAC Newton direction D = -(1/s_d) g A_d^-1 (host fp32)
        D, gD = {}, 0.0
        with torch.no_grad():
            for ln, q in qlin.items():
                g = acc_g[ln].to(dev)
                s = acc_s[ln]
                s = s + PERCDAMP * s.mean()
                Ainv = torch.cholesky_inverse(chol(A_all[akey(ln)]))
                d = -(g / s.unsqueeze(1)) @ Ainv
                gD += float((g * d).sum())
                D[ln] = d.cpu()
                del g, Ainv, d
            torch.cuda.empty_cache()
            # Step length along the combined K-FAC step: backtracking line
            # search with quadratic interpolation + Armijo sufficient decrease
            # (Nocedal & Wright Alg. 3.5; textbook c1=1e-4, safeguard
            # [0.1a, 0.5a]); g.D is the EXACT directional derivative.
            L0 = ls_loss()

            def L_at(a):
                for ln, q in qlin.items():
                    q.Walt = (q.weight_bf16().float()
                              + a * D[ln].to(dev)).to(torch.bfloat16)
                v = ls_loss()
                for q in qlin.values():
                    q.Walt = None
                return v
            alpha, ls_trace = 1.0, []
            L1 = c = None
            for _ in range(40):
                La = L_at(alpha)
                ls_trace.append((alpha, La))
                if L1 is None:
                    L1 = La
                if La <= L0 + 1e-4 * alpha * gD:
                    break
                den = 2.0 * (La - L0 - gD * alpha)
                a_new = (-gD * alpha * alpha / den) if den > 0 \
                    else 0.5 * alpha
                alpha = min(max(a_new, 0.1 * alpha), 0.5 * alpha)
            else:
                alpha = 0.0
            c = ls_trace
            print(f"K41:   line search: L0 {L0:.5f} g.D {gD:.4e} trace "
                  + " ".join(f"({a:.3e},{v:.5f})" for a, v in ls_trace)
                  + f" -> alpha {alpha:.3e} t={time.time() - t0:.0f}s",
                  flush=True)
            moved = tot_w = 0
            old_pc = {}
            for ln, q in qlin.items():
                R, NG, gg, C0 = q.R, q.NG, q.g, q.C0
                W = q.proj(q.master()).view(R, NG, 12).gather(
                    2, q.pc.long()).view(R, NG * gg)[:, :C0]
                T = W + alpha * D.pop(ln).to(dev)
                npc = gptq_project(q, T, A_all[akey(ln)])
                old_pc[ln] = q.pc.cpu().clone()
                full = q.pc.view(R, NG * gg).clone()
                full[:, :C0] = npc.to(torch.uint8)
                assert torch.equal((full // 4).view(R, NG, gg).cpu(),
                                   src_part[ln]), ln
                moved += int((full != q.pc.view(R, NG * gg)).sum())
                tot_w += R * C0
                q.pc.copy_(full.view(R, NG, gg))
                del W, T, npc, full
            torch.cuda.empty_cache()
        info = {"alpha": alpha, "L0": L0, "L1": L1, "gD": gD,
                "ls_trace": c}
        return moved, tot_w, info, old_pc

    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator().manual_seed(0)
    order = []
    hist = []
    kl0 = heldout_kl()
    cur_kl = kl0
    best = (kl0, 0)
    best_state = None

    def snapshot():
        return ([p.detach().to("cpu", copy=True) for p in params],
                {ln: q.pc.detach().cpu().clone() for ln, q in qlin.items()})

    def consider(kl, tag):
        nonlocal best, best_state
        if kl < best[0]:
            best = (kl, tag)
            best_state = snapshot()
            return True
        return False

    code_log = []

    def do_code(at):
        nonlocal cur_kl
        pre = cur_kl
        moved, tot_w, info, old = code_step()
        kl = heldout_kl()
        acc = kl < pre
        if not acc:
            for ln, q in qlin.items():
                q.pc.copy_(old[ln])
            kl = pre
        else:
            cur_kl = kl
            consider(kl, f"code@{at}")
        rec = {"at_step": at, "moved": moved, "n_weights": tot_w,
               "frac": moved / tot_w, **info, "heldout_before": pre,
               "heldout_after_code": kl if acc else None, "accepted": acc}
        code_log.append(rec)
        hist.append({"step": at, "code_step": True, **rec})
        print(f"K41: CODE STEP @{at}: moved {moved}/{tot_w} "
              f"({100 * moved / tot_w:.3f}%) alpha {info['alpha']:.4f} held-out "
              f"{pre:.5f} -> {kl:.5f} {'ACCEPTED' if acc else 'REVERTED'} "
              f"t={time.time() - t0:.0f}s", flush=True)
        del old

    hist.append({"step": 0, "heldout_kl": kl0})
    print(f"K41: step 0 held-out KL {kl0:.5f} t={time.time() - t0:.0f}s",
          flush=True)
    model.train()
    bad = 0
    stop = "steps"
    n_steps = args.smoke_steps or args.steps
    last_code_at = None
    for step in range(1, n_steps + 1):
        if len(order) < args.batch:
            order += torch.randperm(n_tr, generator=gen).tolist()
        sel, order = order[:args.batch], order[args.batch:]
        opt.zero_grad(set_to_none=True)
        lsum = 0.0
        for i in sel:
            l = K40.seq_kl(model, ids_all[i:i + 1].to(dev), h_t[i].to(dev),
                           args.logit_chunk, True) / (S * args.batch)
            l.backward()
            lsum += float(l)
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        sched.step()
        if lsum != lsum:
            raise RuntimeError(f"NaN at step {step}")
        if step % 10 == 0:
            print(f"K41 step {step:4d} train KL {lsum:.5f} gn {float(gn):.2e}"
                  f" lr {sched.get_last_lr()[0]:.2e} t={time.time() - t0:.0f}s"
                  f" mem_peak={torch.cuda.max_memory_allocated(dev)/2**30:.1f}G",
                  flush=True)
        if step % args.eval_every == 0 or step == n_steps:
            kl = heldout_kl()
            hist.append({"step": step, "heldout_kl": kl, "train_kl": lsum})
            prev = cur_kl
            cur_kl = kl
            if consider(kl, step):
                bad = 0
            elif kl == prev:
                pass
            else:
                bad += 1
            print(f"K41: step {step} held-out KL {kl:.5f} (best {best[0]:.5f}"
                  f" @ {best[1]}, bad={bad})", flush=True)
            if bad >= args.patience:
                stop = f"early-stop (patience {args.patience})"
                break
        if step % args.epoch_steps == 0 or step == n_steps:
            do_code(step)
            last_code_at = step
    if last_code_at != step:          # early stop: restore best, code step
        if best_state is not None:
            d, pcs = best_state
            with torch.no_grad():
                for p, b in zip(params, d):
                    p.copy_(b.to(dev))
                for ln, q in qlin.items():
                    q.pc.copy_(pcs[ln].to(dev))
            cur_kl = best[0]
        do_code(f"{step}-final")
    print(f"K41: done ({stop}); best held-out {best[0]:.5f} @ {best[1]} "
          f"(step0 {kl0:.5f}) t={time.time() - t0:.0f}s", flush=True)

    with torch.no_grad():
        if best_state is None:
            # nothing improved: every code step was reverted, so pc is the
            # source; reset levels to the source too.
            for p in params:
                p.zero_()
        else:
            d, pcs = best_state
            for p, b in zip(params, d):
                p.copy_(b.to(dev))
            for ln, q in qlin.items():
                q.pc.copy_(pcs[ln].to(dev))
    if args.no_write:
        print("K41: --no-write; done.")
        return

    # ---------------- write-out ---------------------------------------------
    os.makedirs(out, exist_ok=True)
    n_chg = n_tot = n_code = 0
    for ln, q in qlin.items():
        dpk = os.path.join(src, f"{ln}.dpk.safetensors")
        tensors, meta = dpk_unpack.load_container(dpk, "cpu")
        with safe_open(dpk, framework="pt", device="cpu") as f:
            meta_json = f.metadata()["meta"]
        R, C, C0 = meta["R"], meta["C"], q.C0
        cb = q.final_cb().cpu()
        if bool((K40.adj_changes(cb) > K40.adj_changes(tensors["cb"])).any()):
            raise RuntimeError(f"{ln}: distinct-level count increased")
        code = (q.pc.view(R, -1)[:, :C0].long() % 4).cpu()
        b0 = dpk_unpack.expand_plane(tensors["b0"], C).clone()
        b1 = dpk_unpack.expand_plane(tensors["b1"], C).clone()
        old_code = b0[:, :C0].long() + 2 * b1[:, :C0].long()
        n_code += int((old_code != code).sum())
        b0[:, :C0] = (code & 1).bool()
        b1[:, :C0] = (code >> 1).bool()
        new = {"b0": pack_plane(b0), "b1": pack_plane(b1), "m": tensors["m"],
               "s": tensors["s"], "cb": cb}
        dpk_unpack._validate(new, meta, ln)
        W = dpk_unpack.unpack(new, meta)[:, :C0].contiguous()
        W_live = q.weight_bf16().detach().cpu()
        assert torch.equal(W.view(torch.int16), W_live.view(torch.int16)), ln
        save_file(new, os.path.join(out, f"{ln}.dpk.safetensors"),
                  metadata={"meta": meta_json})
        save_file({"wq": W}, os.path.join(out, f"{ln}.wq.safetensors"),
                  metadata={"meta": meta_json})
        n_chg += int((cb.view(torch.int8) !=
                      tensors["cb"].view(torch.int8)).sum())
        n_tot += cb.numel()
    # byte-compare m/s/meta
    for ln in qlin:
        a = os.path.join(src, f"{ln}.dpk.safetensors")
        b = os.path.join(out, f"{ln}.dpk.safetensors")
        with safe_open(a, framework="pt") as fa, safe_open(b, framework="pt") as fb:
            assert fa.metadata()["meta"] == fb.metadata()["meta"], ln
            for k in ("m", "s"):
                assert torch.equal(fa.get_tensor(k).view(torch.int32),
                                   fb.get_tensor(k).view(torch.int32)), (ln, k)
    print(f"K41: m/s/meta byte-identical for {len(qlin)} sublayers; cb slots "
          f"changed {n_chg}/{n_tot}; codes changed {n_code}", flush=True)
    with open(os.path.join(src, "manifest.json")) as f:
        man = json.load(f)
    man["k41_global_cb_code_kd"] = {
        "src_dir": src, "model": K31.MODEL_NAME, "config": vars(args),
        "rationale": "/path/to/scratch/logs/rerun/k41-rationale.txt",
        "heldout_kl_step0": kl0, "best_heldout_kl": best[0],
        "best_at": str(best[1]), "stop": stop, "code_steps": code_log,
        "history": hist, "cb_slots_changed": n_chg, "cb_slots_total": n_tot,
        "codes_changed": n_code, "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"K41: DONE -> {out} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
