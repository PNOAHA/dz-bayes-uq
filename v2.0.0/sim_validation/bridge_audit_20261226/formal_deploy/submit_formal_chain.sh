#!/usr/bin/env bash
set -euo pipefail
[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
[[ -n "${PAPER_E_CLUSTER_USER:-}" && "$(id -un)" == "$PAPER_E_CLUSTER_USER" &&
   "$(id -u)" != 0 && "$(uname -sm)" == "Linux x86_64" ]] || {
    echo "Requires the configured non-root Linux x86_64 account" >&2
    exit 1
}
BASE="${PAPER_E_DEPLOY_ROOT:?Set the physical parent of the deployment directories}"
[[ "$BASE" == /* && "$BASE" != / && "$BASE" == "$(cd -P "$BASE" && pwd -P)" ]]
F="$BASE/formal"
cd -P "$F"
[[ $PWD == "$F" && -z ${SLURM_JOB_ID:-} ]] || { echo 'Use the physical deployment on login.' >&2; exit 2; }
source slurm/common.sh
sha256sum --strict --quiet -c payload.sha256
exec "$PY" -B code/submit_chain.py "$@"
