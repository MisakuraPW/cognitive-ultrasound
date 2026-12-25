#!/usr/bin/env bash
set -euo pipefail
base="$HOME/casl/jobs/theory34"
task=${2:?task}
rev=${3:?revision}
[[ $rev =~ ^[0-9a-f]{40}$ ]]
case "$task" in
    extract) cpus=6 ;;
    map0|map1|map2) cpus=8 ;;
    ref49|ref70) cpus=2 ;;
    *) exit 2 ;;
esac
job="e34-$task"
if [[ $1 == submit ]]; then
    snapshot="$base/snapshots/$rev"
    [[ $(pwd -P) == "$(cd "$snapshot" && pwd -P)" ]]
    lockfile="$base/.$task.lock"
    exec 7>"$lockfile"
    flock -n 7
    pending=$(squeue -u "$(id -un)" -h -o '%j')
    if grep -Fxq "$job" <<<"$pending" || compgen -G "$base/$task-*" || [[ -e "$base/$job.receipt" ]]; then
        echo "Prior submission $task" >&2
        exit 2
    fi
    parent=${4:-none}
    options=()
    if [[ $task == map* ]]; then
        [[ $parent =~ ^[0-9]+$ ]]
        grep -Fq "Submitted batch job $parent " "$base/e34-extract.receipt"
        options=(--hold --dependency="afterok:$parent")
    fi
    result=$(/usr/bin/sbatch_wrapper --partition=6240-36C-192G --nodes=1 --ntasks-per-node=1 \
        --cpus-per-task="$cpus" --job-name="$job" --time=24:00:00 "${options[@]}" \
        --output="$base/%x-%j.log" "$snapshot/theory34/run.sh" run "$task" "$rev" "$parent" "$(sha256sum "$base/$rev.tar" | cut -d ' ' -f 1)")
    printf '%s\n' "$result" | tee "$base/$job.receipt"
    exit 0
fi
[[ $1 == run ]]
out="$base/$task-${SLURM_JOB_ID:?}"
mkdir "$out"
archive="$base/$rev.tar"
echo "$5  $archive" | sha256sum -c -
cd "$out"
tar xf "$archive"
export E34_REV="$rev" PYTHONPATH="$PWD/src:$PWD/theory34" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset LD_LIBRARY_PATH
cache="$HOME/casl/jobs/localprobe/data-2077401"
py="$HOME/casl/envs/fast-belief/bin/python"
echo "$task $rev $4 $SLURM_JOB_ID $SLURM_CPUS_PER_TASK"
case "$task" in
    extract)
        data=${CASL_SEU_NVME_ROOT:-/seu_nvme/home/chenchuan/$(id -un)/casl}/datasets/CASL-EchoNet-polar
        exec "$py" -u theory34/common.py "$out" "$data" "$cache" ;;
    map*)
        export OPENBLAS_NUM_THREADS="$cpus" MKL_NUM_THREADS="$cpus" OMP_NUM_THREADS="$cpus"
        exec "$py" -u theory34/maps.py "$out" "$base/extract-$4" "${task#map}" ;;
    ref*)
        exec "$py" -u theory34/controls.py "$out" "$cache" "${task#ref}" ;;
esac
