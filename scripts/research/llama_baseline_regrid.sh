#!/bin/bash
# Llama-3.2-1B baseline regrid (2026-07-27): rerun the 8 non-DOML baselines of
# the paper's main 2-bit table on the CURRENT harness. The April campaign's
# llama wt2/c4 PPL carried a ~2x BOS-style inflation (RCA 2026-07-26; FP16
# anchor 20.22/32.00 vs corrected 9.75/14.02; ptb+downstream unaffected).
# Method invocations are VERBATIM from sbatch/run_llama3_1b_benchmark.sh (the
# script that produced the April numbers) - only the eval harness differs.
# Usage: llama_baseline_regrid.sh <slice-uuid> <jobfile>
#   jobfile lines: <tag>|<command run from repo root>
set -u
cd "$(dirname "$0")/../.."
source scripts/env/env_common.sh

SLICE="$1"; JOBFILE="$2"
LOGDIR=/path/to/scratch/logs/rerun
DRV="$LOGDIR/pipe_llama-baselines.drv"
mkdir -p "$LOGDIR"

while IFS='|' read -r TAG CMD; do
    [[ -z "${TAG:-}" || "${TAG:0:1}" == "#" ]] && continue
    if grep -q "eval rc=0 ${TAG} " "$DRV" 2>/dev/null; then
        echo "skip ${TAG}"; continue
    fi
    echo "### ${TAG} START $(date +%T)" >> "$DRV"
    T0=$SECONDS
    (
      export BILLM_BENCH_CSV="$LOGDIR/${TAG}_eval.csv"
      export CUDA_VISIBLE_DEVICES="MIG-${SLICE}"
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      eval "$CMD" > "$LOGDIR/${TAG}.log" 2>&1
    )
    echo "eval rc=$? ${TAG} elapsed=$((SECONDS-T0))s $(date +%T)" >> "$DRV"
done < "$JOBFILE"
echo "### worker ${SLICE:0:8} ${JOBFILE##*/} DONE $(date +%T)" >> "$DRV"
