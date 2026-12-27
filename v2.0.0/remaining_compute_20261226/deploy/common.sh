#!/usr/bin/env bash
# Shared environment, safety checks, and single-thread pinning for a CPU cluster.
set -euo pipefail
umask 027

[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
[[ -n "${PAPER_E_CLUSTER_USER:-}" && "$(id -un)" == "$PAPER_E_CLUSTER_USER" &&
   "$(id -u)" != 0 && "$(uname -sm)" == "Linux x86_64" ]] || {
    echo "Requires the configured non-root Linux x86_64 account" >&2
    exit 1
}
[[ "${PAPER_E_EXCLUDE_NODES:-}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(,[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$ &&
   "${PAPER_E_PARTITION:-}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || {
    echo "Configure the partition and a comma-separated exclusion list of short host names" >&2
    exit 2
}
SUITE_ROOT="${PAPER_E_REM4_ROOT:?Set the physical suite directory}"
export PY_MAIN="${PAPER_E_PY_MAIN:?Configure the main Python interpreter}"
export PY_MR13="${PAPER_E_PY_MR13:?Configure the comparison Python interpreter}"
[[ "$SUITE_ROOT" == /* && "$SUITE_ROOT" != / && "$PY_MAIN" == /* && "$PY_MR13" == /* ]]
[[ "$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" == "$SUITE_ROOT" ]]
export SLURM_EXCLUDE_NODES="$PAPER_E_EXCLUDE_NODES"
export SLURM_PARTITION="$PAPER_E_PARTITION"
HOST_SHORT="$(hostname -s)"
if [[ ",$SLURM_EXCLUDE_NODES," == *",$HOST_SHORT,"* ]]; then
    echo "[FATAL] Refusing to execute on excluded node $HOST_SHORT" >&2
    exit 1
fi

cd -P "$SUITE_ROOT"
if [[ "$PWD" != "$SUITE_ROOT" || "$PWD" != "$(pwd -P)" || "$PWD" == *" "* ]]; then
    echo "[ERROR] Must execute inside physical directory without symlinks/spaces: $SUITE_ROOT" >&2
    exit 1
fi

# Strict single-thread & CPU-only environment variables
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export ARROW_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export OMP_THREAD_LIMIT=1
export OMP_DYNAMIC=FALSE
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE

mkdir -p "$SUITE_ROOT/logs/tmp" "$SUITE_ROOT/results"
export TMPDIR="$SUITE_ROOT/logs/tmp"
export TEMP="$SUITE_ROOT/logs/tmp"
export TMP="$SUITE_ROOT/logs/tmp"

export SLURM_MEM_NODE="${SLURM_MEM_NODE:-64G}"
export SLURM_MEM_MERGE="${SLURM_MEM_MERGE:-8G}"

parse_slurm_jobid() {
    local raw="$1"
    local label="${2:-job}"
    local clean="${raw%%;*}"
    clean="${clean//[[:space:]]/}"
    if [[ ! "$clean" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Invalid Slurm JobID returned for ${label}: '${raw}'" >&2
        return 1
    fi
    printf '%s\n' "$clean"
}

verify_interpreters() {
    if [[ ! -x "$PY_MAIN" ]]; then
        echo "[ERROR] Missing Cluster Python #1: $PY_MAIN" >&2
        exit 1
    fi
    if [[ ! -x "$PY_MR13" ]]; then
        echo "[ERROR] Missing Cluster Python #2: $PY_MR13" >&2
        exit 1
    fi
}

verify_payload_and_data() {
    if [[ ! -f "$SUITE_ROOT/payload.sha256" ]]; then
        echo "[ERROR] Missing $SUITE_ROOT/payload.sha256" >&2
        exit 1
    fi
    if [[ ! -f "$SUITE_ROOT/deploy/data/DATA_SHA256SUMS.txt" ]]; then
        echo "[ERROR] Missing $SUITE_ROOT/deploy/data/DATA_SHA256SUMS.txt" >&2
        exit 1
    fi
    sha256sum --strict --quiet -c "$SUITE_ROOT/payload.sha256"
    (
        cd "$SUITE_ROOT/deploy/data"
        sha256sum --strict --quiet -c DATA_SHA256SUMS.txt
    )
}
