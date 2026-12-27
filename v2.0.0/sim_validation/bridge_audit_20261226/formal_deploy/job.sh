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
[[ "${PAPER_E_EXCLUDE_NODES:-}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(,[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$ &&
   "${PAPER_E_PARTITION:-}" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || {
    echo "Configure the partition and a comma-separated exclusion list of short host names" >&2
    exit 2
}
[[ $PWD == "$F" && $PWD == "$(pwd -P)" ]]
source slurm/common.sh
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NUM_NODES:-} == 1 ]]
[[ ",$PAPER_E_EXCLUDE_NODES," != *",$(hostname -s),"* ]]
sha256sum --strict --quiet -c payload.sha256
opts=(--nodes=1 --ntasks="$SLURM_NTASKS" --cpus-per-task=1 --cpu-bind=cores --kill-on-bad-exit=1
      --exclude="$PAPER_E_EXCLUDE_NODES")
if [[ $1 == compute ]]; then
    opts+=(--open-mode=append --output="$PWD/work/logs/rank-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-%t.log")
fi
srun "${opts[@]}" "$PY" -B code/cluster.py "$@"
if [[ $1 == export ]]; then
    mf="work/sim_validation/return-formal-$SLURM_JOB_ID.sha256"
    out="work/PaperE-formal-$SLURM_JOB_ID.tar"
    [[ ! -e $out && ! -L $out && ! -e $out.partial && ! -L $out.partial ]]
    sha256sum --strict --quiet -c "$mf"
    cut -c67- "$mf" | tar -cf "$out.partial" --verbatim-files-from --no-recursion -T - "$mf"
    tar -df "$out.partial"
    mv "$out.partial" "$out"
    sha256sum "$out" > "$out.sha256"
    cat "$out.sha256"
fi
