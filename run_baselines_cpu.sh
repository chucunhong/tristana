#!/bin/bash
# CPU baselines (CTGAN, TabFairGAN, GReaT) on the ASHE splits, 3,000 records each. Finished seeds are skipped.
cd "$(dirname "$0")"
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log=logs/baselines_cpu.log
for ds in german compas credit_scoring adult acs_income; do
  for m in CTGAN TabFairGAN GReaT; do
    echo "=== $(date +%H:%M) $m $ds" >> $log
    ${PY:-python} scripts/run_baseline.py --method $m --dataset $ds 2>&1 | grep -E "^\[|Error|Traceback" >> $log
  done
done
echo "CPU_QUEUE_DONE" >> $log
