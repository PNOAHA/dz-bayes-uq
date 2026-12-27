#!/usr/bin/env bash
# Single-node Slurm smoke test (<60s): runs minimal fits for EVERY module
# (M-R11, M-R12/15, M-R13, M-R21, M-R22, M-R23) + merge_results.py --smoke.
set -euo pipefail

[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
TARGET_ROOT="${PAPER_E_REM4_ROOT:?Set the physical suite directory}"
cd -P "$TARGET_ROOT"
source deploy/common.sh
verify_interpreters
verify_payload_and_data

if [[ "${1:-}" != "--inside-job" ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        echo "[ERROR] Submit smoke_test.sh from the login node (outside Slurm)." >&2
        exit 2
    fi

    mkdir -p "$SUITE_ROOT/results/smoke" "$SUITE_ROOT/logs"

    echo "[smoke_test] Submitting 1-node Slurm smoke test on partition=$SLURM_PARTITION (mem=$SLURM_MEM_NODE, excluding $SLURM_EXCLUDE_NODES)..."
    RAW_JOB_ID=""
    if RAW_JOB_ID="$(sbatch --parsable \
        --wait \
        --job-name=PE4_smoke \
        --partition="$SLURM_PARTITION" \
        --exclude="$SLURM_EXCLUDE_NODES" \
        --nodes=1 \
        --ntasks=32 \
        --cpus-per-task=1 \
        --mem="$SLURM_MEM_NODE" \
        --time=00:10:00 \
        --output="$SUITE_ROOT/logs/smoke_%j.out" \
        --error="$SUITE_ROOT/logs/smoke_%j.err" \
        "$SUITE_ROOT/deploy/smoke_test.sh" --inside-job)"; then
        :
    else
        SMOKE_RC=$?
        echo "[ERROR] sbatch --wait failed for PE4_smoke (exit=${SMOKE_RC})" >&2
        exit "$SMOKE_RC"
    fi
    JOB_ID=""
    if JOB_ID="$(parse_slurm_jobid "$RAW_JOB_ID" "PE4_smoke")"; then
        :
    else
        exit $?
    fi

    SMOKE_JOB_DIR="$SUITE_ROOT/results/smoke/job_${JOB_ID}"
    SUMMARY_JSON="$SMOKE_JOB_DIR/summary/SUITE_SUMMARY.json"
    SHA_FILE="$SMOKE_JOB_DIR/RESULTS_SHA256SUMS.txt"
    if [[ ! -s "$SUMMARY_JSON" || ! -s "$SHA_FILE" ]]; then
        echo "[ERROR] Smoke job $JOB_ID exited 0 but smoke outputs are missing or empty in $SMOKE_JOB_DIR!" >&2
        exit 1
    fi
    (
        cd "$SMOKE_JOB_DIR"
        sha256sum --strict --quiet -c RESULTS_SHA256SUMS.txt
    )
    echo "SMOKE_JOB_ID=$JOB_ID"
    echo "SMOKE_DIR=$SMOKE_JOB_DIR"
    echo "SMOKE_STATUS=PASS"
    cat "$SUMMARY_JSON"
    exit 0
fi

# --- Inside 1-node 32-core Slurm allocation ---
if [[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_NUM_NODES:-1}" != "1" ]]; then
    echo "[ERROR] smoke_test.sh --inside-job must run inside a 1-node Slurm allocation" >&2
    exit 1
fi

SMOKE_JOB_DIR="$SUITE_ROOT/results/smoke/job_${SLURM_JOB_ID}"
mkdir -p "$SMOKE_JOB_DIR" "$SUITE_ROOT/logs"

T0="$(date +%s)"
echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] Running 6-module smoke suite on $(hostname -s) (Job ${SLURM_JOB_ID}, dir=${SMOKE_JOB_DIR})"

PIDS=()
run_bg_ranks() {
    local py_bin="$1"
    local script="$2"
    local mod_sub="$3"
    local world="$4"
    for (( r=0; r<world; r++ )); do
        "$py_bin" -B "$script" --smoke --rank "$r" --world-size "$world" \
            --out-dir "$SMOKE_JOB_DIR/$mod_sub" \
            > "$SUITE_ROOT/logs/smoke_${SLURM_JOB_ID}_$(basename "$script" .py)_r${r}.log" 2>&1 &
        PIDS+=("$!")
    done
}

# Launch 2-4 single-threaded ranks per module concurrently (16 total <= 32 cores)
run_bg_ranks "$PY_MAIN" "code/run_mr11.py"    "mr11"    2
run_bg_ranks "$PY_MAIN" "code/run_mr12_15.py" "mr12_15" 4
run_bg_ranks "$PY_MR13" "code/run_mr13.py"    "mr13"    2
run_bg_ranks "$PY_MAIN" "code/run_mr21.py"    "mr21"    4
run_bg_ranks "$PY_MAIN" "code/run_mr22.py"    "mr22"    2
run_bg_ranks "$PY_MAIN" "code/run_mr23.py"    "mr23"    2

FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=1
    fi
done

if [[ "$FAIL" -ne 0 ]]; then
    echo "[ERROR] One or more smoke module ranks failed; inspect logs/smoke_${SLURM_JOB_ID}_*.log" >&2
    exit 1
fi

"$PY_MAIN" -B code/merge_results.py --smoke --results-dir "$SMOKE_JOB_DIR"

T1="$(date +%s)"
ELAPSED=$(( T1 - T0 ))
echo "[$(date '+%Y-%m-%dT%H:%M:%S%z')] All 6 modules + merge_results.py --smoke passed in ${ELAPSED}s on $(hostname -s)"
