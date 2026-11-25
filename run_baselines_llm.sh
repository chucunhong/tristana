#!/bin/bash
# LLM baselines (Curated LLM, TabGen-ICL) with backbone qwen3.8-flash on the TRISTANA splits, 3,000 records each.
# Finished seeds are skipped.
cd "$(dirname "$0")"
mkdir -p logs
log=logs/baselines_llm.log
for ds in german compas credit_scoring adult acs_income; do
  ${PY:-python} scripts/propose_roles.py --dataset $ds >> $log 2>&1   # same LLM-selected R as TRISTANA
  for m in CLLM TabGen-ICL; do
    echo "=== $(date +%H:%M) $m $ds" >> $log
    ${PY:-python} scripts/run_baseline.py --method $m --dataset $ds --model Q 2>&1 | grep -E "^\[|Error|Traceback" >> $log
  done
done
echo "LLM_QUEUE_DONE" >> $log
