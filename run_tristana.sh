#!/bin/bash
# TRISTANA as evaluated in the paper: resolving columns selected by the LLM, label model on the resolving columns and
# transported features, selective repair (--gate), 3,000 synthetic records, seeds 0, 1 and 2.
# Finished seeds are skipped, so a stopped queue resumes.
# Usage: ./run_tristana.sh Q german compas credit_scoring adult acs_income     (Q = qwen3.8-flash, D = deepseek-v4.1-flash)
cd "$(dirname "$0")"
mkdir -p logs
m=$1; shift
# stage 1a: the LLM selects the resolving columns once per dataset (roles/<dataset>.json, skipped if present)
for ds in "$@"; do
  ${PY:-python} scripts/propose_roles.py --dataset $ds >> logs/roles.log 2>&1 || { echo "roles failed: $ds"; exit 1; }
done
for ds in "$@"; do
  for s in 0 1 2; do
    [ -f results/$ds/TRISTANA-$m-v5/eps0.0/seed$s.json ] && continue
    echo "=== $(date +%H:%M) $ds $m seed $s" >> logs/queue_ashe.log
    ${PY:-python} scripts/run_tristana.py --dataset $ds --model $m --seeds $s --budgets 0.0 --variant v5 \
      --label-mode model --gate --n-syn 3000 >> logs/${ds}_${m}.log 2>&1
    echo "=== $(date +%H:%M) done $ds $m seed $s (exit $?)" >> logs/queue_ashe.log
  done
done
echo "QUEUE_DONE $m" >> logs/queue_ashe.log
