#!/bin/bash
# SDOML reviewer-ablation grid (2026-07-25): calib-transfer / seed-variance /
# alternation ablation, via the SAME honest 6-step chain as every paper SDOML
# row (dump -> honest bpw -> block-tune fp8 -> assign-tune pair -> honest bpw
# -> restore + full eval). Env pass-throughs (unset = paper recipe verbatim):
#   CRB_SDOML_CALIB (wikitext2|c4)  CRB_SDOML_SEED (int)  CRB_SDOML_NITER (int)
# Usage: sdoml_ablation_grid.sh <slice-uuid> <jobfile>
#   jobfile lines: <HF-model> <model-sub> <sparsity-pct> <calib> <seed> <niter> <tagsuffix>
set -u
cd "$(dirname "$0")/../.."
source scripts/env/env_common.sh

SLICE="$1"; JOBFILE="$2"
LOGDIR=/path/to/scratch/logs/rerun
DRV="$LOGDIR/pipe_sdoml-ablation.drv"
mkdir -p "$LOGDIR"

while read -r MODEL SUB SPCT CALIB SEED NITER SUFFIX BITS; do
    [[ -z "${MODEL:-}" || "${MODEL:0:1}" == "#" ]] && continue
    if [[ "$SPCT" -lt 10 ]]; then SFRAC="0.0${SPCT}"; else SFRAC="0.${SPCT}"; fi
    TAG="sdoml-s${SPCT}-${SUFFIX}-${SUB}"
    DD="downloads/doml_dumps/${SUB}/sdoml-s${SPCT}-${SUFFIX}"
    if grep -q "eval rc=0 ${TAG} " "$DRV" 2>/dev/null; then
        echo "skip ${TAG}"; continue
    fi
    echo "### ${TAG} START $(date +%T)" >> "$DRV"
    T0=$SECONDS
    (
      export CRB_SDOML_CALIB="$CALIB" CRB_SDOML_SEED="$SEED" CRB_SDOML_NITER="$NITER"
      [[ -n "${BITS:-}" ]] && export CRB_SDOML_BITS="$BITS"   # optional 8th col: codebook bits (K=2**bits)
      export BILLM_BENCH_CSV="$LOGDIR/${TAG}_eval.csv"
      export CUDA_VISIBLE_DEVICES="MIG-${SLICE}"
      mkdir -p "downloads/doml_dumps/${SUB}"
      {
        echo "=== [1/6] SDOML dump -> ${DD} (calib=$CALIB seed=$SEED niter=$NITER) ==="
        if [ ! -f "${DD}/manifest.json" ] || ! ls "${DD}"/*.sdpk.safetensors >/dev/null 2>&1; then
            python3 -u kernels/pack/sdoml_dump.py --run --model "$MODEL" --sparsity "$SFRAC" --dump-dir "$DD" || { echo "FATAL: dump"; exit 1; }
        else echo "dump exists - skip"; fi
        echo "=== [2/6] honest bpw (base) ===" && python3 -u kernels/pack/sdoml_honest_bpw.py --dir "$DD" || { echo "FATAL: bpw0"; exit 1; }
        echo "=== [3/6] block tune ==="
        if [ ! -f "${DD}-btuned/manifest.json" ] || ! ls "${DD}-btuned"/*.sdpk.safetensors >/dev/null 2>&1; then
            python3 -u kernels/pack/sdoml_block_tune.py --src "$DD" --batch 4 --stream-chunk 4 || { echo "FATAL: btune"; exit 1; }
        else echo "btuned exists - skip"; fi
        echo "=== [4/6] assign tune (pair) ==="
        EVAL_DIR="${DD}-btuned"
        if [ ! -f "${DD}-atuned/manifest.json" ]; then
            python3 -u kernels/pack/sdoml_assign_tune.py --src "${DD}-btuned" --mode pair --batch 2 --stream-chunk 2 || echo "WARN: atune failed - shipping btuned (house precedent)"
        fi
        if [ -f "${DD}-atuned/manifest.json" ] && ls "${DD}-atuned"/*.sdpk.safetensors >/dev/null 2>&1; then
            EVAL_DIR="${DD}-atuned"
        fi
        echo "=== [5/6] honest bpw (FINAL: $EVAL_DIR) ===" && python3 -u kernels/pack/sdoml_honest_bpw.py --dir "$EVAL_DIR" || { echo "FATAL: bpwF"; exit 1; }
        echo "=== [6/6] restore + full eval ($EVAL_DIR) ==="
        python3 -u kernels/pack/sdoml_restore_eval.py --dir "$EVAL_DIR" --model "$MODEL" --eval-extra-ppl --full-eval || { echo "FATAL: restore-eval"; exit 1; }
      } > "$LOGDIR/${TAG}.log" 2>&1
    )
    echo "eval rc=$? ${TAG} elapsed=$((SECONDS-T0))s $(date +%T)" >> "$DRV"
done < "$JOBFILE"
echo "### worker ${SLICE:0:8} ${JOBFILE##*/} DONE $(date +%T)" >> "$DRV"
