#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname "$0")/.." && pwd -P)
root="$HOME/casl/jobs/data-prep"
[[ $(realpath "$root") == /seu_share/* ]]
if [[ ${1:-} == submit ]]; then
    exec 9>"$root/.cmr23-submit.lock"
    flock -n 9
    running=$(squeue -h -u "$(id -un)" -n cmr23-cine -o "%i")
    if [[ -n $running ]]; then echo "ACTIVE $running"; exit 0; fi
    rev=$(git -C "$repo" rev-parse HEAD)
    /usr/bin/sbatch_wrapper --partition=6126-24C-192G --nodes=1 --ntasks-per-node=1 --cpus-per-task=2 \
        --time=24:00:00 --chdir="$repo" --job-name=cmr23-cine --output="$root/cmr23-%j.log" \
        "$repo/scripts/seu_cmr23.sh" run "$rev"
elif [[ ${1:-} == run ]]; then
    : "${SLURM_JOB_ID:?}"
    exec 8>"$root/.cmr23-run.lock"
    flock -n 8
    stage="$root/cmr23-$SLURM_JOB_ID"
    mkdir -p "$stage"
    git archive "$2" scripts/cmr23_download.py scripts/cmr23_files.csv | tar -x -C "$stage"
    echo "$2" > "$stage/revision.txt"
    "$HOME/casl/envs/casl/bin/python" -Bu "$stage/scripts/cmr23_download.py"
else
    exit 2
fi
