#!/usr/bin/env bash
# Submit balanced Slurm job arrays for all 6 Option 4 modules (39 nodes x 32 CPUs)
# plus an --dependency=afterok:... merge/summary/SHA-256 job.
# Prints all JobIDs in machine-readable format and archives logs/submitted_jobs.json.
set -euo pipefail

[[ $# == 0 || ( $# == 1 && $1 == "--dry-run" ) ]] || { echo "Usage: submit_chain.sh [--dry-run]" >&2; exit 2; }
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
    TARGET_ROOT="${PAPER_E_REM4_ROOT:?Set the physical suite directory}"
    cd -P "$TARGET_ROOT"
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        echo "[ERROR] Run submit_chain.sh from the login node (outside Slurm)." >&2
        exit 2
    fi
    source deploy/common.sh
    verify_interpreters
    verify_payload_and_data
else
    SUITE_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
    SLURM_PARTITION="${PAPER_E_PARTITION:-example}"
    SLURM_EXCLUDE_NODES="${PAPER_E_EXCLUDE_NODES:-example11,example21}"
    SLURM_MEM_NODE="${SLURM_MEM_NODE:-64G}"
    SLURM_MEM_MERGE="${SLURM_MEM_MERGE:-8G}"
fi

SUBMIT_BATCH_TS="$(date '+%Y-%m-%dT%H:%M:%S%z')"

atomic_write_log_file() {
    local target="$1"
    local content="$2"
    local tmp="${target%/*}/.${target##*/}.tmp.$$.$RANDOM"
    if ! printf '%s\n' "$content" > "$tmp"; then
        rm -f "$tmp"
        echo "[ERROR] Failed writing temporary log file: $tmp" >&2
        return 1
    fi
    if [[ -n "${PY_MAIN:-}" && -x "${PY_MAIN:-}" ]]; then
        if ! "$PY_MAIN" -c 'import os, sys; fd = os.open(sys.argv[1], os.O_RDONLY); os.fsync(fd); os.close(fd)' "$tmp"; then
            rm -f "$tmp"
            echo "[ERROR] Failed fsyncing temporary log file: $tmp" >&2
            return 1
        fi
    else
        sync || {
            rm -f "$tmp"
            echo "[ERROR] sync failed while writing $target" >&2
            return 1
        }
    fi
    if ! mv -f "$tmp" "$target"; then
        rm -f "$tmp"
        echo "[ERROR] Failed atomically replacing log file: $target" >&2
        return 1
    fi
}

append_submit_ledger() {
    local job_label="$1"
    local job_id="$2"
    local ledger_path="$SUITE_ROOT/logs/submit_ledger.tsv"
    local now_ts=""
    if ! now_ts="$(date '+%Y-%m-%dT%H:%M:%S%z')"; then
        echo "[ERROR] Failed querying timestamp for ${job_label}" >&2
        return 1
    fi
    if ! printf '%s\t%s\t%s\t%s\n' "$now_ts" "$SUBMIT_BATCH_TS" "$job_label" "$job_id" >> "$ledger_path"; then
        echo "[ERROR] Failed appending ${job_label} (${job_id}) to ${ledger_path}" >&2
        return 1
    fi
}

# Balanced Option 4 array layout (total 39 nodes = 1,248 cores out of 79 idle nodes; ~3-5 min total walltime):
#   mr11:    3 nodes (96 ranks)  ->  3,045 fits (~32 fits/rank)
#   mr12_15: 4 nodes (128 ranks) ->  6,120 fits (~48 fits/rank, incl. 2,503 fast 2D)
#   mr13:    4 nodes (128 ranks) ->    360 runs (120 cond-seed pairs x 3 samplers; <=1 pair/rank, Python #2)
#   mr21:    5 nodes (160 ranks) ->  4,560 fits + 60x1000 PPC (~28.5 fits/rank)
#   mr22:   20 nodes (640 ranks) -> 36,375 fits (~57 fits/rank)
#   mr23:    3 nodes (96 ranks)  ->    216 runs (4.3k/33k/131k step ladder; <=1 131k run/rank)
NODES_MR11=3
NODES_MR12_15=4
NODES_MR13=4
NODES_MR21=5
NODES_MR22=20
NODES_MR23=3

LAST_SUBMITTED_JOBID=""

submit_array() {
    local mod="$1"
    local n_nodes="$2"
    local wall_limit="$3"
    local max_idx=$(( n_nodes - 1 ))
    LAST_SUBMITTED_JOBID=""
    local cmd=(
        sbatch --parsable
        --job-name="PE4_${mod}"
        --partition="$SLURM_PARTITION"
        --exclude="$SLURM_EXCLUDE_NODES"
        --array="0-${max_idx}"
        --nodes=1
        --ntasks=32
        --cpus-per-task=1
        --mem="$SLURM_MEM_NODE"
        --time="$wall_limit"
        --output="$SUITE_ROOT/logs/${mod}_arr%a_%A.out"
        --error="$SUITE_ROOT/logs/${mod}_arr%a_%A.err"
        "$SUITE_ROOT/deploy/slurm_worker.sh" "$mod" "$n_nodes"
    )
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] ${cmd[*]}" >&2
        LAST_SUBMITTED_JOBID="DRY_${mod}"
        return 0
    fi

    local raw_id="" clean_id="" rc=0
    if raw_id="$("${cmd[@]}")"; then
        rc=0
    else
        rc=$?
        echo "[ERROR] sbatch failed for PE4_${mod} (exit=${rc}); aborting submission chain." >&2
        return "$rc"
    fi

    if clean_id="$(parse_slurm_jobid "$raw_id" "PE4_${mod}")"; then
        :
    else
        rc=$?
        echo "[ERROR] parse_slurm_jobid failed for PE4_${mod}; aborting submission chain." >&2
        return "${rc:-1}"
    fi

    if [[ -z "$clean_id" || ! "$clean_id" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Empty or non-numeric JobID '${clean_id}' for PE4_${mod}; aborting submission chain." >&2
        return 1
    fi

    if ! append_submit_ledger "PE4_${mod}" "$clean_id"; then
        return 1
    fi

    LAST_SUBMITTED_JOBID="$clean_id"
}

submit_array mr11 "$NODES_MR11" "00:30:00" || exit $?
J_MR11="$LAST_SUBMITTED_JOBID"

submit_array mr12_15 "$NODES_MR12_15" "00:30:00" || exit $?
J_MR12_15="$LAST_SUBMITTED_JOBID"

submit_array mr13 "$NODES_MR13" "00:30:00" || exit $?
J_MR13="$LAST_SUBMITTED_JOBID"

submit_array mr21 "$NODES_MR21" "00:40:00" || exit $?
J_MR21="$LAST_SUBMITTED_JOBID"

submit_array mr22 "$NODES_MR22" "00:45:00" || exit $?
J_MR22="$LAST_SUBMITTED_JOBID"

submit_array mr23 "$NODES_MR23" "00:40:00" || exit $?
J_MR23="$LAST_SUBMITTED_JOBID"

if [[ "$DRY_RUN" -eq 0 ]]; then
    for jid_chk in "$J_MR11" "$J_MR12_15" "$J_MR13" "$J_MR21" "$J_MR22" "$J_MR23"; do
        if [[ -z "$jid_chk" || ! "$jid_chk" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] Invalid array JobID '${jid_chk}' detected before merge submission." >&2
            exit 1
        fi
    done
fi

DEP_CHAIN="afterok:${J_MR11}:${J_MR12_15}:${J_MR13}:${J_MR21}:${J_MR22}:${J_MR23}"
MERGE_CMD=(
    sbatch --parsable
    --job-name="PE4_merge"
    --partition="$SLURM_PARTITION"
    --exclude="$SLURM_EXCLUDE_NODES"
    --dependency="$DEP_CHAIN"
    --nodes=1
    --ntasks=1
    --cpus-per-task=1
    --mem="$SLURM_MEM_MERGE"
    --time="00:20:00"
    --output="$SUITE_ROOT/logs/merge_%j.out"
    --error="$SUITE_ROOT/logs/merge_%j.err"
    "$SUITE_ROOT/deploy/slurm_worker.sh" merge 1
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] ${MERGE_CMD[*]}" >&2
    J_MERGE="DRY_merge"
else
    RAW_MERGE=""
    MERGE_RC=0
    if RAW_MERGE="$("${MERGE_CMD[@]}")"; then
        MERGE_RC=0
    else
        MERGE_RC=$?
        echo "[ERROR] sbatch failed for PE4_merge (exit=${MERGE_RC}); aborting." >&2
        exit "$MERGE_RC"
    fi
    if J_MERGE="$(parse_slurm_jobid "$RAW_MERGE" "PE4_merge")"; then
        :
    else
        MERGE_RC=$?
        echo "[ERROR] parse_slurm_jobid failed for PE4_merge; aborting." >&2
        exit "${MERGE_RC:-1}"
    fi
    if [[ -z "$J_MERGE" || ! "$J_MERGE" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Empty or non-numeric JobID '${J_MERGE}' for PE4_merge; aborting." >&2
        exit 1
    fi
    if ! append_submit_ledger "PE4_merge" "$J_MERGE"; then
        exit 1
    fi
fi

JSON_LINE="{\"submitted_at\":\"${SUBMIT_BATCH_TS}\",\"partition\":\"${SLURM_PARTITION}\",\"exclude\":\"${SLURM_EXCLUDE_NODES}\",\"mem_node\":\"${SLURM_MEM_NODE}\",\"mem_merge\":\"${SLURM_MEM_MERGE}\",\"total_array_nodes\":39,\"jobs\":{\"M_R11\":\"${J_MR11}\",\"M_R12_15\":\"${J_MR12_15}\",\"M_R13\":\"${J_MR13}\",\"M_R21\":\"${J_MR21}\",\"M_R22\":\"${J_MR22}\",\"M_R23\":\"${J_MR23}\",\"MERGE\":\"${J_MERGE}\"},\"dependency\":\"${DEP_CHAIN}\"}"

if [[ "$DRY_RUN" -eq 0 ]]; then
    atomic_write_log_file "$SUITE_ROOT/logs/submitted_jobs_${J_MERGE}.json" "$JSON_LINE" || exit 1
    atomic_write_log_file "$SUITE_ROOT/logs/submitted_jobs.json" "$JSON_LINE" || exit 1
fi

echo "JOBID_M_R11=${J_MR11}"
echo "JOBID_M_R12_15=${J_MR12_15}"
echo "JOBID_M_R13=${J_MR13}"
echo "JOBID_M_R21=${J_MR21}"
echo "JOBID_M_R22=${J_MR22}"
echo "JOBID_M_R23=${J_MR23}"
echo "JOBID_MERGE=${J_MERGE}"
echo "SUBMIT_JSON=${JSON_LINE}"
