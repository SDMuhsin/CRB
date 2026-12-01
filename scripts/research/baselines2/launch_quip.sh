#!/usr/bin/env bash
# QuIP# stage runner. args: <slice-uuid> <tag> <model> <stage> [extra run_quip args...]
cd /path/to/CRB || exit 1
echo 500 > /proc/self/oom_score_adj  # own launcher only
source ./scripts/env/env_common.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="MIG-$1" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${OMP:-4}
export TMPDIR=/path/to/scratch/cache/tmp
SL=$1; B=/path/to/scratch/baselines2; TAG=$2; M=$3; ST=$4; shift 4
source $B/logs/guard.sh; case "$ST" in e2e) NEED=20;; eval) NEED=15;; *) NEED=20;; esac; [[ "$TAG" == l2-7b* ]] && case "$ST" in eval) NEED=27;; e2e) NEED=15;; *) NEED=25;; esac; mem_guard $NEED quip-$TAG-$ST
echo "$$ $(date +%F_%T) quip-$TAG-$ST" > /path/to/scratch/baselines2/logs/pids/quip-$TAG-$ST.launcher.pid  # launcher PID; python = its child
echo "### quip-$TAG-$ST START $(date '+%F %H:%M:%S') slice=${SL:0:8} ###" >> $B/logs/quip/quip.drv
SECONDS=0
/path/to/scratch/env/bin/python -u src/run_quip.py "$M" --stage $ST --work $B/quip/$TAG "$@" >> $B/logs/quip/$TAG-$ST.log 2>&1
echo "quip-$TAG-$ST rc=$? ${SECONDS}s $(date '+%F %H:%M:%S')" >> $B/logs/quip/quip.drv
