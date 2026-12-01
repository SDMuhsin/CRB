#!/usr/bin/env bash
# AQLM calibration = upstream README 2-bit command, nbits_per_codebook=15 (paper's 2.02-bit "1x15 g8" row config).
# args: <slice-uuid> <tag> <model> <dataset-path>
cd /path/to/CRB || exit 1
source ./scripts/env/env_common.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="MIG-$1" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${OMP:-4}
export TMPDIR=/path/to/scratch/cache/tmp
B=/path/to/scratch/baselines2; TAG=$2
source $B/logs/guard.sh; case "$TAG" in l2-7b*) NEED=80;; llama*|phi*) NEED=82;; *) NEED=50;; esac; mem_guard $NEED aqlm-$TAG
echo "$$ $(date +%F_%T) aqlm-$TAG" > /path/to/scratch/baselines2/logs/pids/aqlm-$TAG.launcher.pid  # launcher PID; python = its child
echo "### aqlm-$TAG START $(date '+%F %H:%M:%S') slice=${1:0:8} ###" >> $B/logs/aqlm/aqlm.drv
SECONDS=0
/path/to/scratch/env/bin/python -u src/aqlm_main_crb.py "$3" "$4" \
 --nsamples=1024 --val_size=128 --num_codebooks=1 --nbits_per_codebook=15 --in_group_size=8 \
 --relative_mse_tolerance=0.01 --finetune_batch_size=32 --finetune_max_epochs=10 --finetune_early_stop=3 \
 --finetune_keep_best --local_batch_size=1 --offload_activations --resume --save $B/ckpt/aqlm/$TAG \
 >> $B/logs/aqlm/$TAG.log 2>&1
echo "aqlm-$TAG rc=$? ${SECONDS}s $(date '+%F %H:%M:%S')" >> $B/logs/aqlm/aqlm.drv
