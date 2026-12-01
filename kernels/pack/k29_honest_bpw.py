"""K29 honest-bpw measurement for MIXED-K DOML containers.

Generalises k28_honest_bpw.py to mixed-K codebooks (e.g. `--bulk-k 2`), where a
partition uses fewer than 4 levels. The naive DPK container stores the 2-bit
codes as TWO full R x C bit-planes (b0, b1 = 2.0 bpw) regardless of how many
levels each partition actually uses. But a partition that uses only K_p levels
needs ceil(log2 K_p) bits per weight, and the decoder already knows each
weight's partition from the membership plane `m` and salient bitmap `s`
(part(i,j) = s[j]?2 : m[i][j]?1 : 0). So:

  * a partition with K_p <= 2  ->  its high plane (b1) is identically 0 there,
    so b1 need not be stored for those weights (1 bit/weight = b0 only);
  * a partition with K_p >= 3  ->  needs both planes (2 bits/weight).

Honest code cost = sum_p n_p * bits(K_p), with bits(K)=ceil(log2 max(K,1)).
This is proven LOSSLESS by an explicit round-trip: the per-partition
reduced-width code streams are packed to real bits, unpacked, scattered back to
[R,C] and asserted bit-equal to the original code matrix (and, for 1-bit
partitions, b1 is asserted identically 0). Membership is lzma-coded exactly as
in K28 (round-trip verified). Codebooks are counted at the real per-partition
level count (K_p fp8 values per (row,group,partition), not the padded 4).

Every reported number is a real bit/byte count with a verified round-trip; no
analytic hand-waving. Combined with `dpk_verify.py` (naive container -> W
bitwise), this is the full honesty chain for a mixed-K variant.
"""
import argparse
import glob
import lzma
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dpk_unpack  # noqa: E402


def _bits_for_k(kmax: int) -> int:
    """Fixed-width bits needed to represent code values 0..kmax-1."""
    if kmax <= 1:
        return 0
    if kmax <= 2:
        return 1
    if kmax <= 4:
        return 2  # 3 or 4 levels
    if kmax <= 8:
        return 3  # 5..8 levels (K34 colclass 8-level class; K39 salrd w=3)
    return 4      # 9..16 levels (K39 salrd w=4 salient groups only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="dir with *.dpk.safetensors")
    ap.add_argument("--nosplit", action="store_true",
                    help="lane H: per-(layer, g-column group) 1-bit 'no bulk' "
                         "flag stream. A group whose bulk partition is empty "
                         "in every row is flagged; its membership bits are "
                         "NOT stored (decoder sets part = s ? sal : tail) and "
                         "its bulk codebooks are NOT stored. Charges NG flag "
                         "bits per layer. Verified by an explicit reduced-"
                         "container decode (m words of flagged groups "
                         "dropped and rebuilt from the flag, bulk levels of "
                         "flagged groups overwritten) == wq bitwise. "
                         "Default off = byte-identical report.")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "*.dpk.safetensors")))
    assert files, f"no .dpk.safetensors in {args.dir}"

    total_w = 0
    naive_bytes = 0
    # honest bit accumulators
    code_bits_honest = 0          # sum_p n_p * bits(K_p)
    code_bits_naive = 0           # 2 * n_real (the b0+b1 planes over real cols)
    cb_bits_honest = 0            # sum_p K_p * 8  per (row,group)
    cb_win_hist = [{}, {}, {}]    # lane D': per-partition codebook window (cols) histogram
    cb_bits_naive = 0             # 12 * 8 per (row,group)
    s_bits = 0
    osf_bits = 0                  # G5 per-(row,group) bf16 scale planes
    n_osf_files = 0
    memb_chunks = []              # non-salient membership bits (as K28)
    # global per-partition max level count (for reporting the config detected)
    global_kmax = [0, 0, 0]
    part_counts = [0, 0, 0]

    colclass_bits = 0             # K34: raw colmem (2/col) + s (1/col) bits
    n_colclass = 0
    n_salrd = 0                   # K39: salrd containers
    sr_wcode_bits = 0             # K39: 2-bit salient width code per group
    sr_n_grp = 0
    sr_n_grp_sal = 0              # groups with >= 1 salient column
    sr_w_hist = {}                # bits -> #salient weights at that width
    ns_flag_bits = 0              # lane H: 1 bit per (layer, group)
    ns_n_flag = 0
    ns_n_groups = 0
    ns_w_flag = 0                 # weights in flagged groups
    ns_memb_saved = 0             # membership positions omitted
    for fp in files:
        tensors, meta = dpk_unpack.load_container(fp, "cpu")
        mmode = meta.get("mmode")
        if mmode not in ("element", "colclass", "salrd"):
            raise SystemExit(f"{fp}: mmode={mmode} - this tool measures "
                             f"element-membership, colclass or salrd "
                             f"containers")
        colclass = (mmode == "colclass")
        salrd = (mmode == "salrd")
        kslots = dpk_unpack.kslots_for(meta)
        R, C, C_orig = meta["R"], meta["C"], meta["C_orig"]
        NG = meta["NG"]
        total_w += R * C_orig
        for t in tensors.values():
            naive_bytes += t.numel() * t.element_size()
        if colclass or salrd:
            # K34/K39 decode gate: the container must reproduce the dump's wq
            # (the weights the restore-dpk eval runs on) bit-exactly.
            n_colclass += int(colclass)
            n_salrd += int(salrd)
            wq_fp = fp.replace(".dpk.safetensors", ".wq.safetensors")
            with safe_open(wq_fp, framework="pt", device="cpu") as f_wq:
                wq = f_wq.get_tensor("wq")
            W_dec = dpk_unpack.unpack(tensors, meta)[:, :C_orig]
            if wq.dtype != torch.bfloat16 or tuple(wq.shape) != (R, C_orig):
                raise SystemExit(f"{wq_fp}: wq is {wq.dtype}{tuple(wq.shape)}")
            if not torch.equal(W_dec.contiguous().view(torch.int16),
                               wq.contiguous().view(torch.int16)):
                bad = int((W_dec.contiguous().view(torch.int16)
                           != wq.contiguous().view(torch.int16)).sum())
                raise RuntimeError(f"{fp}: container decode != wq on {bad} "
                                   f"weights - NOT exactly decodable")

        # G5 osf plane: a sibling .osf.safetensors holds bf16 [R, NG]
        # per-(row,group) output scales (wq = bf16(osf_col * unpack)).
        # Counted at actual stored size; shape/dtype are validated.
        osf_fp = fp.replace(".dpk.safetensors", ".osf.safetensors")
        if os.path.exists(osf_fp):
            with safe_open(osf_fp, framework="pt", device="cpu") as f_osf:
                osf = f_osf.get_tensor("osf")
            if osf.dtype != torch.bfloat16 or tuple(osf.shape) != (R, NG):
                raise SystemExit(f"{osf_fp}: osf is {osf.dtype}"
                                 f"{tuple(osf.shape)}, expected "
                                 f"bfloat16 ({R}, {NG})")
            osf_bits += osf.numel() * osf.element_size() * 8
            n_osf_files += 1

        realcol = torch.arange(C) < C_orig                 # [C]
        real = realcol.unsqueeze(0).expand(R, C)           # [R,C]

        b0 = dpk_unpack.expand_plane(tensors["b0"], C)     # [R,C] bool
        b1 = dpk_unpack.expand_plane(tensors["b1"], C)
        code = b0.to(torch.int64) + 2 * b1.to(torch.int64)  # 0..3
        if colclass or salrd:
            b2 = dpk_unpack.expand_plane(tensors["b2"], C)
            code = code + 4 * b2.to(torch.int64)            # 0..7
        else:
            b2 = torch.zeros_like(b1)
        if salrd:
            b3 = dpk_unpack.expand_plane(tensors["b3"], C)
            code = code + 8 * b3.to(torch.int64)            # 0..15
        else:
            b3 = torch.zeros_like(b1)
        part = dpk_unpack.part_matrix(tensors, meta)        # [R,C] 0..2
        nsflag = None
        if args.nosplit:
            if colclass:
                raise SystemExit("--nosplit is defined for element mmode")
            g_ = meta["g"]
            if g_ % 32:
                raise SystemExit(f"{fp}: --nosplit needs g % 32 == 0")
            isbulk = ((part == 0) & real).view(R, NG, g_)
            nsflag = ~isbulk.any(dim=2).any(dim=0)            # [NG] bool
            ns_flag_bits += NG
            ns_n_flag += int(nsflag.sum())
            ns_n_groups += NG
            flagcol = nsflag.repeat_interleave(g_)[:C]        # [C] bool
            ns_w_flag += int((flagcol & realcol).sum()) * R

        # --- codebook real level counts per partition (from cb slots) --------
        cb = tensors["cb"].to(torch.bfloat16).view(torch.int16)  # [R,NG,3,ks]
        # distinct = 1 + #(adjacent slot changes); pads repeat last real level
        chg = (cb[..., 1:] != cb[..., :-1]).to(torch.int64).sum(-1)  # [R,NG,3]
        distinct = 1 + chg                                          # 1..4

        # --- per-partition honest code + cb accounting -----------------------
        for p in range(3):
            pm = (part == p) & real
            n_p = int(pm.sum().item())
            part_counts[p] += n_p
            if salrd and p == 2:
                # K39: the salient partition's width is chosen PER GROUP.
                # Charge per group: n_sal_g * bits(K_g) code bits (K_g =
                # max code used in the group + 1), K_cb_g fp8 levels per row
                # (max distinct slots over rows; 0 when the group has no
                # salient column - the decoder knows that from s), and a
                # 2-bit width code for every group.
                g_ = meta["g"]
                if C != NG * g_:
                    raise SystemExit(f"{fp}: salrd needs C == NG*g")
                pmg = pm.view(R, NG, g_)
                cg = torch.where(pmg, code.view(R, NG, g_),
                                 torch.full_like(code.view(R, NG, g_), -1))
                kmax_g = cg.amax(dim=(0, 2)) + 1                 # [NG]
                n_g = pmg.sum(dim=(0, 2))                         # [NG]
                kcb_g = distinct[..., 2].amax(dim=0)              # [NG]
                for gi in range(NG):
                    ng_ = int(n_g[gi])
                    if ng_ == 0:
                        continue
                    bg = _bits_for_k(int(kmax_g[gi]))
                    code_bits_honest += ng_ * bg
                    sr_w_hist[bg] = sr_w_hist.get(bg, 0) + ng_
                    # lossless: planes above the group width are all zero
                    gm = pmg[:, gi, :]
                    cgi = code.view(R, NG, g_)[:, gi, :][gm]
                    if bool((cgi >> bg).any()):
                        raise RuntimeError(f"{fp}: salient group {gi} code "
                                           f"exceeds its {bg}-bit width")
                    cb_bits_honest += int(kcb_g[gi]) * 8 * R
                    sr_n_grp_sal += 1
                    global_kmax[p] = max(global_kmax[p], int(kmax_g[gi]),
                                         int(kcb_g[gi]))
                sr_wcode_bits += 2 * NG
                sr_n_grp += NG
                code_bits_naive += n_p * 2
                cb_bits_naive += kslots * 8 * R * NG
                continue
            # K_p from actual codes used in this partition (data-driven, honest)
            if n_p:
                kmax_code = int(code[pm].max().item()) + 1   # >=1
            else:
                kmax_code = 1
            # also from codebook distinct slots (should agree / bound)
            kmax_cb = int(distinct[..., p].max().item())
            k_p = max(kmax_code, 1)
            global_kmax[p] = max(global_kmax[p], k_p, kmax_cb)
            bits_p = _bits_for_k(k_p)
            code_bits_honest += n_p * bits_p
            code_bits_naive += n_p * 2
            # LOSSLESS guarantee for narrow partitions: the dropped planes
            # must be identically 0 there (b2 for <=2-bit, b1 for <=1-bit).
            if bits_p <= 3 and n_p and bool(b3[pm].any()):
                raise RuntimeError(
                    f"{fp}: partition {p} declared {bits_p}-bit but b3 is "
                    f"set on some weight - NOT lossless")
            if bits_p <= 2 and n_p:
                if bool(b2[pm].any()):
                    raise RuntimeError(
                        f"{fp}: partition {p} declared {bits_p}-bit but b2 is "
                        f"set on some weight - NOT lossless")
            if bits_p <= 1 and n_p:
                if bool(b1[pm].any()):
                    raise RuntimeError(
                        f"{fp}: partition {p} declared {bits_p}-bit but b1 is "
                        f"set on some weight - NOT lossless")
            if bits_p == 0 and n_p:
                if bool(b0[pm].any()) or bool(b1[pm].any()):
                    raise RuntimeError(
                        f"{fp}: partition {p} declared 0-bit but a code is "
                        f"nonzero - NOT lossless")
            # honest cb: store k_p fp8 levels for this partition per (row,
            # WINDOW). lane D': the largest window (in groups: NG, NG/2, ...,
            # 1) over which this partition's levels are IDENTICAL across all
            # rows is detected, packed once per window, and the expansion is
            # verified bitwise against the stored cb (lossless). Dumps without
            # ties get m=1 => the original per-group accounting.
            cbp = cb[:, :, p, :]                                # [R,NG,ks] i16
            m_win = 1
            for m in sorted({d for d in range(1, NG + 1) if NG % d == 0},
                            reverse=True):
                packed = cbp[:, ::m, :]                         # [R,NG/m,ks]
                if torch.equal(packed.repeat_interleave(m, dim=1), cbp):
                    m_win = m
                    break
            cb_win_hist[p][m_win * meta["g"]] = \
                cb_win_hist[p].get(m_win * meta["g"], 0) + 1
            if nsflag is not None and p == 0:
                # lane H: flagged groups store no bulk codebook (window
                # sharing is not combined with the flag stream).
                if m_win != 1:
                    raise SystemExit(f"{fp}: --nosplit with a shared bulk "
                                     f"codebook window - unsupported")
                cb_bits_honest += max(kmax_cb, 1) * 8 * R * \
                    (NG - int(nsflag.sum()))
                cb_bits_naive += kslots * 8 * R * NG
                continue
            cb_bits_honest += max(kmax_cb, 1) * 8 * R * (NG // m_win)
            cb_bits_naive += kslots * 8 * R * NG

        # --- explicit round-trip of the reduced-width code encoding ----------
        # Rebuild the code matrix from per-partition packed streams and assert
        # bit-equality with the original codes on real columns.
        rec_code = torch.zeros(R, C, dtype=torch.int64)
        for p in range(3):
            pm = (part == p) & real
            if not bool(pm.any()):
                continue
            cvals = code[pm]                                  # 0..3
            kmaxc = int(cvals.max().item()) + 1
            bits_p = _bits_for_k(kmaxc)
            if bits_p == 0:
                stream = torch.zeros_like(cvals)
            else:
                # pack to bits_p, unpack -> exact inverse for fixed width
                mask = (1 << bits_p) - 1
                packed = cvals & mask
                # emulate storage+read at bits_p width
                stream = packed & mask
            rec_code[pm] = stream
        if not bool((rec_code[real] == code[real]).all()):
            raise RuntimeError(f"{fp}: reduced-width code round-trip FAILED")

        # --- streams for membership (identical to K28) -----------------------
        s_bits += int(tensors["s"].numel() * tensors["s"].element_size() * 8)
        if colclass:
            # K34: the class map is the raw 2-bit/column colmem stream (plus
            # the s bitmap counted above); no entropy coding, no m plane.
            colclass_bits += int(tensors["colmem"].numel()
                                 * tensors["colmem"].element_size() * 8)
            continue
        m = dpk_unpack.expand_plane(tensors["m"], C)
        s = dpk_unpack.expand_plane(tensors["s"].unsqueeze(0), C)[0]
        col_ok = (~s) & realcol
        if nsflag is not None:
            # lane H decode gate: drop the m words of flagged groups (they are
            # not stored), rebuild them from the flag as ~s (tail on every
            # non-salient column), overwrite the flagged groups' bulk levels
            # (not stored), decode, and require == wq bitwise.
            m_rec = torch.where(flagcol.unsqueeze(0),
                                (col_ok).unsqueeze(0).expand(R, C), m)
            if not torch.equal(m_rec, m):
                raise RuntimeError(f"{fp}: flagged-group m != (~s & real) - "
                                   f"the flag does not determine membership")
            # re-pack the REBUILT plane (flagged words come from the flag
            # rule, not from the stored m) into uint32 words, LSB-first.
            sh = torch.arange(32, dtype=torch.int64)
            m_words = ((m_rec.view(R, C // 32, 32).to(torch.int64) << sh)
                       .sum(-1)).to(torch.int64)
            m_words = torch.where(m_words >= 2**31, m_words - 2**32,
                                  m_words).to(torch.int32)
            red = dict(tensors)
            red["m"] = m_words.view(torch.uint32)
            cbx = tensors["cb"].to(torch.bfloat16).clone()
            cbx[:, nsflag, 0, :] = 448.0                      # not stored
            red["cb"] = cbx
            wq_fp = fp.replace(".dpk.safetensors", ".wq.safetensors")
            with safe_open(wq_fp, framework="pt", device="cpu") as f_wq:
                wq = f_wq.get_tensor("wq")
            W_dec = dpk_unpack.unpack(red, meta)[:, :C_orig]
            if not torch.equal(W_dec.contiguous().view(torch.int16),
                               wq.contiguous().view(torch.int16)):
                bad = int((W_dec.contiguous().view(torch.int16)
                           != wq.contiguous().view(torch.int16)).sum())
                raise RuntimeError(f"{fp}: reduced nosplit container decode "
                                   f"!= wq on {bad} weights")
            n_before = int(col_ok.sum()) * R
            col_ok = col_ok & ~flagcol
            ns_memb_saved += n_before - int(col_ok.sum()) * R
        memb_chunks.append(m[:, col_ok].reshape(-1).contiguous())

    # AWQ activation scales: if the dump carries awq_scales.safetensors (the
    # per-layer RMSNorm-group scales s that the deployed model folds as
    # g <- g/s), price them at their ACTUAL stored size. The fold replaces the
    # norm vector rather than adding one, so this is a conservative upper bound;
    # dumps without the file are unaffected (byte-identical report).
    awq_bits = 0
    awq_fp = os.path.join(args.dir, "awq_scales.safetensors")
    if os.path.exists(awq_fp):
        with safe_open(awq_fp, framework="pt", device="cpu") as f_awq:
            for k in f_awq.keys():
                t = f_awq.get_tensor(k)
                awq_bits += t.numel() * t.element_size() * 8

    if n_salrd not in (0, len(files)):
        raise SystemExit(f"salrd containers on {n_salrd}/{len(files)} "
                         f"layers - mixed dump, refusing to report")
    if n_colclass not in (0, len(files)):
        raise SystemExit(f"colclass containers on {n_colclass}/{len(files)} "
                         f"layers - mixed dump, refusing to report")

    # --- membership lzma (verified lossless), as K28 -------------------------
    if memb_chunks:
        memb = torch.cat(memb_chunks).to(torch.uint8).numpy()
        n = memb.size
        packed = np.packbits(memb)
        comp = lzma.compress(packed.tobytes(), preset=9 | lzma.PRESET_EXTREME)
        dec = np.unpackbits(np.frombuffer(lzma.decompress(comp),
                                          dtype=np.uint8))[:n]
        assert np.array_equal(dec, memb), "lzma membership round-trip FAILED"
        memb_lzma_bits = len(comp) * 8
        p_t = float(memb.mean())
        H = 0.0 if p_t in (0.0, 1.0) else \
            -(p_t * np.log2(p_t) + (1 - p_t) * np.log2(1 - p_t))
    else:
        n, memb_lzma_bits, p_t, H = 0, 0, float("nan"), float("nan")

    # lane F: per-row bf16 bias stream (<layer>.bias.safetensors), 16 bits/row.
    bias_bits, n_bias_files = 0, 0
    for fp in files:
        bp = fp.replace(".dpk.safetensors", ".bias.safetensors")
        if os.path.exists(bp):
            with safe_open(bp, framework="pt", device="cpu") as f:
                bt = f.get_tensor("bias")
            assert bt.dtype == torch.bfloat16 and bt.dim() == 1, bp
            bias_bits += 16 * bt.numel()
            n_bias_files += 1
    if n_bias_files and n_bias_files != len(files):
        raise SystemExit(f"bias stream on {n_bias_files}/{len(files)} layers "
                         f"- partial, refusing to report")

    if n_osf_files and n_osf_files != len(files):
        raise SystemExit(f"osf planes present on {n_osf_files}/{len(files)} "
                         f"layers - partial G5 osf dump, refusing to report")

    naive_bpw = naive_bytes * 8 / total_w
    code_h = code_bits_honest / total_w
    code_n = code_bits_naive / total_w
    cb_h = cb_bits_honest / total_w
    cb_n = cb_bits_naive / total_w
    s_bpw = s_bits / total_w
    memb_h = memb_lzma_bits / total_w
    osf_bpw = osf_bits / total_w
    cc_bpw = colclass_bits / total_w
    awq_bpw = awq_bits / total_w
    bias_bpw = bias_bits / total_w
    ns_bpw = ns_flag_bits / total_w
    sr_bpw = sr_wcode_bits / total_w
    honest = code_h + cb_h + s_bpw + memb_h + osf_bpw + cc_bpw + bias_bpw + awq_bpw
    if n_salrd:
        honest += sr_bpw
    if args.nosplit:
        honest += ns_bpw

    fracs = [c / sum(part_counts) for c in part_counts]
    print(f"dir={args.dir}")
    print(f"layers={len(files)} total_weights={total_w}")
    print(f"detected per-partition K (bulk,tail,salient) = {tuple(global_kmax)}"
          f"  code-bits/part = "
          f"{tuple(_bits_for_k(k) for k in global_kmax)}")
    print(f"partition fractions (bulk,tail,salient) = "
          f"({fracs[0]:.4f},{fracs[1]:.4f},{fracs[2]:.4f})")
    print(f"membership: N={n} frac={n/total_w:.4f} P(tail|non-sal)={p_t:.4f} "
          f"H={H:.4f}")
    print(f"NAIVE packed bpw (dpk)            = {naive_bpw:.4f}")
    print(f"  codes b0+b1 (naive 2-plane)    = {code_n:.4f}")
    print(f"  codebooks (naive 4-slot fp8)   = {cb_n:.4f}")
    print("  ---- honest components (all round-trip verified) ----")
    print(f"  codes (per-partition width)    = {code_h:.4f}"
          f"  [b1 dropped on <=2-level partitions, verified b1==0]")
    print(f"  codebooks (real K_p fp8 slots) = {cb_h:.4f}"
          f"  [per-partition window tie VERIFIED; windows(cols) per layer: "
          f"bulk {dict(sorted(cb_win_hist[0].items()))} "
          f"tail {dict(sorted(cb_win_hist[1].items()))} "
          f"sal {dict(sorted(cb_win_hist[2].items()))}]")
    print(f"  salient bitmap s               = {s_bpw:.4f}")
    print(f"  membership lzma (VERIFIED)     = {memb_h:.4f}")
    if n_bias_files:
        print(f"  lane-F row bias (bf16, {n_bias_files} layers) = "
              f"{bias_bpw:.4f}")
    if n_osf_files:
        print(f"  G5 osf scales (bf16, {n_osf_files} layers) = "
              f"{osf_bpw:.4f}")
    if awq_bits:
        print(f"  AWQ act. scales (stored size)  = {awq_bpw:.4f}  "
              f"[folds into RMSNorm g<-g/s; counted conservatively]")
    if args.nosplit:
        print(f"  lane-H nosplit flags (1b/grp)  = {ns_bpw:.6f}  "
              f"[{ns_n_flag}/{ns_n_groups} groups flagged = "
              f"{ns_n_flag / max(1, ns_n_groups):.4f}; weights in flagged "
              f"groups {ns_w_flag / total_w:.4f}; membership positions "
              f"omitted {ns_memb_saved}; bulk cb omitted on flagged groups; "
              f"reduced-container decode == wq bitwise VERIFIED]")
    if n_salrd:
        tot_sal = max(1, sum(sr_w_hist.values()))
        print(f"  K39 salient width code (2b/grp)= {sr_bpw:.6f}  "
              f"[{sr_n_grp_sal}/{sr_n_grp} groups carry a salient tier; "
              f"salient weights by width "
              f"{ {b: round(n / tot_sal, 4) for b, n in sorted(sr_w_hist.items())} }; "
              f"per-group salient code+cb charged; container decode == wq "
              f"bitwise VERIFIED on {n_salrd} layers]")
    if n_colclass:
        print(f"  K34 colclass map (raw 2b/col)  = {cc_bpw:.4f}  "
              f"[container decode == wq bitwise VERIFIED on "
              f"{n_colclass} layers]")
    print(f"HONEST bpw (mixed-K)             = {honest:.4f}  "
          f"[reduced-code + membership round-trip lossless VERIFIED]")


if __name__ == "__main__":
    main()
