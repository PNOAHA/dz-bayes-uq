# Sourced only in the physical package root.
set -euo pipefail
umask 077
[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
[[ -n "${PAPER_E_CLUSTER_USER:-}" && "$(id -un)" == "$PAPER_E_CLUSTER_USER" &&
   "$(id -u)" != 0 && "$(uname -sm)" == "Linux x86_64" ]] || {
    echo "Requires the configured non-root Linux x86_64 account" >&2
    exit 1
}
[[ "$PWD" == "$(pwd -P)" && "$PWD" != *" "* && -f payload.sha256 && -f source.sha256 ]] || {
    echo "Change to the physical package directory without spaces" >&2
    exit 1
}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 ARROW_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 TORCH_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' OMP_DYNAMIC=FALSE
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export TMPDIR="$PWD/work/tmp" TEMP="$PWD/work/tmp" TMP="$PWD/work/tmp"
PY="$PWD/work/.venv/bin/python"
