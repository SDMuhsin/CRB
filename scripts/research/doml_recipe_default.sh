#!/usr/bin/env bash
# =====================================================================================================
# DOML default recipe (2026-11-09): "sens + exact-fp8 DP codebooks + local-anchor + K42"
#
#   1. k36_layer_sens.py                         per-layer sensitivities s_l (RD weighting)
#   2. doml_group_refit.py build                 K=(2,4,4) g=256, hdiag cb weight, intra-block GPTQ,
#                                                refit 2, fp8(e4m3) codebooks, --bulk-k 2,
#                                                --rd-split LAMBDA --rd-grid-hi 0.99 --rd-sens s_l,
#                                                --cb-design dp  (fp8-exact DP codebook design at it 0,
#                                                replaces Lloyd-then-round; open-loop)
#   3. k31_block_tune.py   --target local --anchor   300 st, lr 0.01, batch 4
#   4. k31_assign_tune.py  --target local --anchor   pair mode, 500 st (+150 retune), knobs below
#   5. K42 = k40_global_cb_kd.py --steps 1200    1200-step ceiling, held-out (n=32) KL early stop
#                                                (eval-every 20, patience 3: script defaults)
#   6. k29_honest_bpw.py                         honest rate of the build and of the final dump
#
# Provenance: commands copied verbatim from /path/to/scratch/lane_cbdesign/p2/build_dp.sh (step 2)
# and chain_dp.sh (steps 3-5) = the k44-dp reference runs on Qwen3-4B (lam 1.76e-12 -> 2.2454 bpw) and
# Llama-3.2-3B (lam 5.172e-13 -> 2.2347 bpw); dumps downloads/doml_dumps/*/k44-dp-*; pre-registration
# and val gate in lane_cbdesign/p2/PREREG_dp.txt (GO 2026-11-09). = previous default (k36 sens +
# local-anchor + K42, e.g. na-phi4 / na-g3 launchers) + --cb-design dp. The argparse default of
# doml_group_refit.py stays --cb-design lloyd so older launchers / the Lloyd path reproduce unchanged.
# Not part of the recipe (and therefore not run here): the VAL-gate eval, test evals.
#
# usage:  doml_recipe_default.sh <MODEL> <OUT> <LAMBDA | bpw:LO:HI:AIM:LAM0>
#   MODEL  HF id or local path (Gemma-3: the extracted text decoder, e.g.
#          /path/to/scratch/models/gemma-3-4b-pt-text; run.get_model gates on the name).
#   OUT    dump prefix; the build lands in ${OUT}-lam<LAMBDA>-g256, refinement appends
#          -btuned-localanchor / -atuned-localanchor / -atuned-localanchor-gkdes (final dump).
#   LAMBDA fixed RD multiplier (--rd-split), or
#   bpw:LO:HI:AIM:LAM0  rate-only bisection: build at LAM0, measure the k29 honest rate, step lambda
#          in log space (secant through the two closest measured points; first step uses slope
#          -0.3 bpw per ln-lambda) towards AIM until a build lands in [LO, HI]; the FIRST in-window
#          build is taken (rate is the only criterion, nothing is evaluated). MAX_BISECT (6) builds.
# env:
#   SLICE        MIG uuid (without "MIG-"); default: inherit CUDA_VISIBLE_DEVICES
#   LOGP         log prefix (default ${OUT}.); files ${LOGP}<stage>.log, driver ${LOGP}recipe.drv
#   SENS         reuse an existing k36 json instead of recomputing (k36 is deterministic PER SLICE TYPE:
#                on Phi-4-mini a 2g.48gb slice gave early-layer s up to 7x off the 1g.24gb result, which
#                is bitwise-reproducible; all reference sens were computed on 1g.24gb slices -> use one)
#   STREAMS_CPU  =1 adds --streams-cpu to k31 (pinned host RAM for streams; memory-only, same numbers)
#   STOP_AFTER   =build: stop after the (bisected) build + k29
# Robustness (no knob changes): a step that dies with CUDA OOM (co-tenants on shared MIG slices) or
# "Transport endpoint is not connected" (/scratch hiccup) is re-run fresh, max 4 attempts; finished
# stages leave ${LOGP}<stage>.done markers and are skipped on re-invocation.
# =====================================================================================================
set +e
MODEL="$1"; OUT="$2"; LSPEC="$3"
[ -z "$LSPEC" ] && { sed -n '2,45p' "$0"; exit 2; }
cd /path/to/CRB || exit 1
source ./scripts/env/env_common.sh >/dev/null 2>&1
[ -n "$SLICE" ] && export CUDA_VISIBLE_DEVICES="MIG-$SLICE"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/path/to/scratch/cache/tmp
LOGP="${LOGP:-${OUT}.}"; D="${LOGP}recipe.drv"; mkdir -p "$(dirname "$D")"
SC=""; [ "$STREAMS_CPU" = 1 ] && SC="--streams-cpu"
say() { echo "$* $(date '+%F %H:%M:%S')" >> "$D"; }

# run_step <name> <logfile> cmd... : fresh re-run on OOM / stale-mount errors, max 4 attempts
run_step() {
  local name="$1" logf="$2"; shift 2
  [ -f "${LOGP}${name}.done" ] && { say "skip    $name (done)"; return 0; }
  local a rc
  for a in 1 2 3 4; do
    SECONDS=0; "$@" > "$logf" 2>&1; rc=$?
    say "$name rc=$rc ${SECONDS}s attempt=$a slice=${CUDA_VISIBLE_DEVICES:4:8}"
    [ $rc -eq 0 ] && { touch "${LOGP}${name}.done"; return 0; }
    if grep -q "OutOfMemoryError\|CUDA out of memory" "$logf" 2>/dev/null; then w=180
    elif grep -q "Transport endpoint is not connected" "$logf" 2>/dev/null; then w=600
    else return $rc; fi
    mv "$logf" "${logf%.log}.fail$a.txt"; say "retry   $name in ${w}s"; sleep $w
  done
  return 1
}
bpw_of() { grep -i 'HONEST bpw' "$1" 2>/dev/null | tail -1 | sed -E 's/.*= *([0-9.]+).*/\1/'; }

say "### RECIPE START model=$MODEL out=$OUT lambda=$LSPEC ###"
# ---- 1. k36 sensitivities -----------------------------------------------------------------------
if [ -z "$SENS" ]; then
  SENS="${LOGP}k36_sens.json"
  run_step sens "${LOGP}k36_sens.log" python -u kernels/pack/k36_layer_sens.py --model "$MODEL" --out "$SENS" || exit 1
fi
say "sens    $SENS"

# ---- 2. build (+ rate-only lambda bisection) ------------------------------------------------------
build() {  # build <lambda> -> sets BPW
  local LAM="$1" DD="${OUT}-lam$1-g256"
  [ -f "${LOGP}build_lam$LAM.done" ] || rm -rf "$DD"
  run_step "build_lam$LAM" "${LOGP}lam${LAM}_build.log" \
    python -u kernels/pack/doml_group_refit.py --run --model "$MODEL" --g 256 --dump-dir "$DD" \
      --codebook-dtype float8_e4m3fn --cb-weight hdiag --intra-block-gptq --refit-iters 2 \
      --bulk-k 2 --rd-split "$LAM" --rd-grid-hi 0.99 --rd-sens "$SENS" --cb-design dp || return 1
  python kernels/pack/k29_honest_bpw.py --dir "$DD" > "${LOGP}lam${LAM}_bpw.log" 2>&1
  BPW=$(bpw_of "${LOGP}lam${LAM}_bpw.log"); say "bpw     lam=$LAM honest=$BPW"
  [ -n "$BPW" ]
}
if [[ "$LSPEC" == bpw:* ]]; then
  IFS=: read -r _ LO HI AIM LAM <<< "$LSPEC"
  PTS=""; n=0
  while :; do
    n=$((n+1)); build "$LAM" || exit 1
    PTS="$PTS $LAM,$BPW"
    if python3 -c "import sys; sys.exit(0 if $LO <= $BPW <= $HI else 1)"; then
      say "select  lam=$LAM bpw=$BPW in [$LO,$HI] (first in-window build; rate only)"; break; fi
    [ $n -ge "${MAX_BISECT:-6}" ] && { say "FAIL    no lambda in window after $n builds"; exit 1; }
    LAM=$(python3 - "$AIM" $PTS <<'PY'
import sys, math
aim = float(sys.argv[1]); P = [tuple(map(float, s.split(","))) for s in sys.argv[2:]]
P.sort(key=lambda p: abs(p[1] - aim)); (l1, b1) = P[0]
slope = -0.3
if len(P) > 1:
    (l2, b2) = P[1]
    if abs(math.log(l1) - math.log(l2)) > 1e-9 and b1 != b2: slope = (b1 - b2) / (math.log(l1) - math.log(l2))
    if slope >= 0: slope = -0.3
print("%.4g" % (l1 * math.exp((aim - b1) / slope)))
PY
)
    say "bisect  points:$PTS -> next lam=$LAM (aim $AIM)"
  done
else
  LAM="$LSPEC"; build "$LAM" || exit 1
fi
DD="${OUT}-lam${LAM}-g256"; echo "$DD" > "${LOGP}build_dump.txt"
[ "$STOP_AFTER" = build ] && { say "### STOP after build: $DD ###"; exit 0; }

# ---- 3. block tune (local target + anchor) ---------------------------------------------------------
run_step btune "${LOGP}btune.log" \
  python -u kernels/pack/k31_block_tune.py --src "$DD" --out "${DD}-btuned-localanchor" --target local --anchor \
    --steps 300 --lr 0.01 --batch 4 --stream-chunk 4 $SC || exit 1
# ---- 4. assignment tune (local target + anchor) ----------------------------------------------------
run_step atune "${LOGP}atune.log" \
  python -u kernels/pack/k31_assign_tune.py --src "${DD}-btuned-localanchor" --out "${DD}-atuned-localanchor" --target local --anchor \
    --mode pair --steps 500 --lr 0.03 --lr-lev 0.001 \
    --gamma 4.0 --reg-frac 0.05 --reg-start 0.65 --h0 0.1 --beta-hi 18.0 --beta-lo 2.0 --warmup-frac 0.2 \
    --drift-max 0.0 --drift-start 0.5 --retune-steps 150 --retune-lr 0.01 --batch 4 --grad-clip 1.0 --stream-chunk 4 $SC || exit 1
# ---- 5. K42 global codebook KD (1200-step ceiling, held-out early stop) ----------------------------
FINAL="${DD}-atuned-localanchor-gkdes"
run_step k42 "${LOGP}k42.log" \
  python -u kernels/pack/k40_global_cb_kd.py --src "${DD}-atuned-localanchor" --out "$FINAL" --steps 1200 || exit 1
# ---- 6. honest rate of the final dump ---------------------------------------------------------------
python kernels/pack/k29_honest_bpw.py --dir "$FINAL" > "${LOGP}k42_bpw.log" 2>&1
say "bpw     final honest=$(bpw_of "${LOGP}k42_bpw.log")"
echo "$FINAL" > "${LOGP}final_dump.txt"
say "### RECIPE DONE final=$FINAL ###"
