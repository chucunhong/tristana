#!/bin/bash
# CPU baselines (CTGAN, TabFairGAN, GReaT) on the TRISTANA splits, 3,000 records each. Finished seeds are skipped.
cd "$(dirname "$0")"
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log=logs/baselines_cpu.log
for ds in german compas credit_scoring adult acs_income; do
  ${PY:-python} scripts/propose_roles.py --dataset $ds >> $log 2>&1   # same LLM-selected R as TRISTANA
  for m in CTGAN TabFairGAN GReaT; do
    echo "=== $(date +%H:%M) $m $ds" >> $log
    ${PY:-python} scripts/run_baseline.py --method $m --dataset $ds 2>&1 | grep -E "^\[|Error|Traceback" >> $log
  done
done
echo "CPU_QUEUE_DONE" >> $log
