#!/usr/bin/env bash
# Unified Slurm node worker for all 6 Option 4 compute arrays + final merge job.
set -euo pipefail

[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
TARGET_ROOT="${PAPER_E_REM4_ROOT:?Set the physical suite directory}"
cd -P "$TARGET_ROOT"
source deploy/common.sh

if [[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_NUM_NODES:-1}" != "1" ]]; then
    echo "[ERROR] slurm_worker.sh must run inside a 1-node Slurm allocation" >&2
    exit 1
fi

verify_interpreters
verify_payload_and_data

MODE="${1:?Usage: slurm_worker.sh <mr11|mr12_15|mr13|mr21|mr22|mr23|merge> [array_count]}"
ARRAY_COUNT="${2:-1}"

if [[ "$MODE" == "merge" ]]; then
    echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] Starting final merge_results.py on $(hostname -s) (Job ${SLURM_JOB_ID})"
    exec "$PY_MAIN" -B code/merge_results.py
fi

case "$MODE" in
    mr11|mr12_15|mr21|mr22|mr23)
        PY_BIN="$PY_MAIN"
        ;;
    mr13)
        PY_BIN="$PY_MR13"
        ;;
    *)
        echo "[ERROR] Unknown module mode: $MODE" >&2
        exit 1
        ;;
esac

SCRIPT="code/run_${MODE}.py"
ARRAY_ID="${SLURM_ARRAY_TASK_ID:-0}"
NTASKS="${SLURM_NTASKS:-32}"

echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] Module=$MODE ArrayTask=${ARRAY_ID}/${ARRAY_COUNT} Tasks=${NTASKS} Host=$(hostname -s) Py=$PY_BIN"

srun --nodes=1 \
     --ntasks="$NTASKS" \
     --cpus-per-task=1 \
     --cpu-bind=cores \
     --kill-on-bad-exit=1 \
     --exclude="$SLURM_EXCLUDE_NODES" \
     --open-mode=append \
     --output="$SUITE_ROOT/logs/${MODE}_arr${ARRAY_ID}_rank%t_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}.log" \
     bash -c '
         set -euo pipefail
         [[ ",${SLURM_EXCLUDE_NODES:?}," != *",$(hostname -s),"* ]]
         PY_EXEC="$1"
         PY_SCRIPT="$2"
         ARR_ID="$3"
         ARR_CNT="$4"
         N_TASKS="$5"
         GLOBAL_RANK=$(( ARR_ID * N_TASKS + SLURM_PROCID ))
         WORLD_SIZE=$(( ARR_CNT * N_TASKS ))
         exec "$PY_EXEC" -B "$PY_SCRIPT" --rank "$GLOBAL_RANK" --world-size "$WORLD_SIZE"
     ' _ "$PY_BIN" "$SCRIPT" "$ARRAY_ID" "$ARRAY_COUNT" "$NTASKS"
