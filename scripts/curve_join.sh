#!/bin/bash -l
set -eo pipefail
root=$HOME/casl
jobs=$root/jobs/acceleration
if [[ $1 == submit ]]; then
    rev=$2; shift 2
    [[ $(git rev-parse HEAD) == "$rev" ]]
    title=testcurve-merge
    if [[ $1 == --a6000 ]]; then
        title=testcurve-a6000-merge
        shift
        [[ $# == 6 ]]
    elif [[ $# == 1 ]]; then title=testcurve-pareto; else [[ $# == 6 ]]; fi
    exec 9>"$root/runtime/$title.lock"
    flock -n 9
    [[ -z $(squeue -h -u "$(id -un)" -n casl-$title -o %i) ]]
    if compgen -G "$jobs/$title-*/complete.json" >/dev/null; then exit 2; fi
    i=0
    wait=()
    for id in "$@"; do
        [[ $id =~ ^[0-9]+$ ]]
        job=$(sacct -X -nP -u "$(id -un)" -j "$id" -o JobID,JobName%62,State)
        if [[ $title == testcurve-a6000-merge ]]; then
            [[ $job == "$id|casl-phase3-testcurve-a6000-$i|"* ]]
            [[ $(sacct -X -nP -j "$id" -o Partition) == gpu-A6000 ]]
        elif [[ $title == testcurve-pareto ]]; then
            [[ $job == "$id|casl-testcurve-merge|"* ]]
        else
            [[ $job == "$id|casl-phase3-testcurve$i|"* ]]
        fi
        case "${job##*|}" in
            COMPLETED) : ;;
            RUNNING|PENDING|COMPLETING|CONFIGURING) wait+=("$id") ;;
            *) exit 2 ;;
        esac
        i=$((i+1))
    done
    deps=()
    if (( ${#wait[@]} )); then
        ids=$(IFS=:; echo "${wait[*]}")
        deps=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
    fi
    src=$(mktemp -d "$root/runtime/testcurve-merge.XXXXX")
    git archive "$rev" src scripts configs | tar xf - -C "$src"
    echo "$rev" > "$src/revision.txt"
    /usr/bin/sbatch_wrapper "${deps[@]}" --partition=6240-36C-192G --job-name=casl-$title \
        --nodes=1 --ntasks-per-node=1 --cpus-per-task=3 --time=00:45:00 --output="$jobs/%x-%j.log" \
        "$src/scripts/curve_join.sh" run "$src" "$@"
    exit
fi
[[ $1 == run && -n $SLURM_JOB_ID ]]
cd "$2"; shift 2
out=$jobs/${SLURM_JOB_NAME#casl-}-$SLURM_JOB_ID
mkdir -p "$out"
cp revision.txt "$out/"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$out/.mpl"
if [[ $SLURM_JOB_NAME == casl-testcurve-a6000-merge ]]; then
    exec "$root/envs/casl/bin/python" -u -m cognitive_ultrasound.curve_join "$out" --a6000 "$@"
fi
if [[ $# == 1 ]]; then
    exec "$root/envs/casl/bin/python" -u -m cognitive_ultrasound.curve_frontier "$out" "$jobs/testcurve-merge-$1"
fi
exec "$root/envs/casl/bin/python" -u -m cognitive_ultrasound.curve_join "$out" "$@"
