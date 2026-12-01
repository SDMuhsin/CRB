#!/usr/bin/env bash
# baselines2 eval = dpr-launch_eval.sh protocol: ONE pass --full_eval (wt2/c4/ptb PPL @2048, MMLU-5shot, HS, ARC-e/c)
# + --eval_tasks ext (piqa, winogrande, boolq, openbookqa, lambada_openai, gsm8k, truthfulqa_mc2), per-item recorder on.
# args: <slice-uuid> <method: aqlm|quip|pvrel> <model-key: qwen4b|llama3b|phi4|g3>
cd /path/to/CRB || exit 1
echo 500 > /proc/self/oom_score_adj  # own launcher only
source ./scripts/env/env_common.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="MIG-$1" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/path/to/scratch/cache/tmp
B=/path/to/scratch/baselines2; L=$B/logs/eval; K=$3
case "$K" in
  qwen4b)  M=Qwen/Qwen3-4B ;;
  llama3b) M=meta-llama/Llama-3.2-3B ;;
  phi4)    M=microsoft/Phi-4-mini-instruct ;;
  g3)      M=/path/to/scratch/models/gemma-3-4b-pt-text ;;
  l2-7b)   M=NousResearch/Llama-2-7b-hf ;;
  *) echo "unknown model $K"; exit 2 ;;
esac
P=$L/$2-$K-
source $B/logs/guard.sh; mem_guard 15 eval-$2-$K
echo "$$ $(date +%F_%T) eval-$2-$K" > /path/to/scratch/baselines2/logs/pids/eval-$2-$K.launcher.pid  # launcher PID; python = its child
export CRB_PER_ITEM_OUT=${P}items.json BILLM_BENCH_CSV=${P}eval.csv
case "$2" in
  aqlm)  CMD="src/run_aqlm.py $M --aqlm_dir $B/ckpt/aqlm/$K-1x15g8 --tag aqlm-1x15g8" ;;
  pvrel) CMD="src/run_aqlm.py $M --hf_release ${PVREL:?} --tag pv-release" ;;
  quip)  CMD="src/run_quip.py $M --stage eval --work $B/quip/$K" ;;
  *) echo "unknown method $2"; exit 2 ;;
esac
for a in 1 2 3; do
  rm -f $CRB_PER_ITEM_OUT $BILLM_BENCH_CSV
  echo "### $2-$K EVAL START $(date '+%F %H:%M:%S') slice=${1:0:8} attempt=$a ###" >> $L/eval.drv
  SECONDS=0
  /path/to/scratch/env/bin/python -u $CMD --full_eval --eval_extra_ppl --eval_tasks ext > ${P}eval.log 2>&1
  rc=$?; echo "$2-$K eval rc=$rc ${SECONDS}s $(date '+%F %H:%M:%S')" >> $L/eval.drv
  [ $rc -eq 0 ] && break
  if grep -q "OutOfMemoryError\|CUDA out of memory" ${P}eval.log; then w=180
  elif grep -q "Transport endpoint is not connected" ${P}eval.log; then w=600; else exit 1; fi
  mv ${P}eval.log ${P}eval.fail$a.txt; sleep $w
done
