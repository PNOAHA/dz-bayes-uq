#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ "${PAPER_E_CLUSTER_ENABLE:-}" == "1" ]] || { echo "Cluster actions disabled" >&2; exit 2; }
[[ -n "${PAPER_E_CLUSTER_USER:-}" && "$(id -un)" == "$PAPER_E_CLUSTER_USER" &&
   "$(id -u)" != 0 && "$(uname -sm)" == "Linux x86_64" ]] || {
    echo "Requires the configured non-root Linux x86_64 account" >&2
    exit 1
}
BASE="${PAPER_E_DEPLOY_ROOT:?Set the physical parent of the deployment directories}"
[[ "$BASE" == /* && "$BASE" != / && "$BASE" == "$(cd -P "$BASE" && pwd -P)" ]]
F="$BASE/formal"
A="$BASE/audit"
SP="$BASE/speedup"
[[ $# == 0 && ! -e "$F" && ! -L "$F" ]] || { echo 'No arguments. Need an unused formal directory.' >&2; exit 2; }
[[ $(realpath -- "$0") == "$A/formal_deploy/deploy_formal.sh" ]]
cd -P "$A"
[[ $PWD == "$A" ]]
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONPYCACHEPREFIX
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
sha256sum --strict --quiet -c SHA256SUMS_design.txt
"$SP/work/.venv/bin/python" -B formal_deploy/assemble.py
cd -P "$F"
[[ $PWD == "$F" ]]
sha256sum --strict --quiet -c payload.sha256
(cd source && sha256sum --strict --quiet -c ../source.sha256)
bash offline/install.sh
source slurm/common.sh
"$PY" -B code/stage.py check
"$PY" -B code/submit_chain.py --verify-only
echo "Deployment verified in $F. No jobs submitted."
