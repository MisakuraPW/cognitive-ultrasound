#!/bin/bash -l
set -eo pipefail
root=$HOME/casl
jobs=$root/jobs/acceleration
if [[ $1 == submit ]]; then
    rev=$2; shift 2
    [[ $# == 6 && $(git rev-parse HEAD) == "$rev" ]]
    exec 9>"$root/runtime/testcurve-merge.lock"
    flock -n 9
    [[ -z $(squeue -h -u "$(id -un)" -n casl-testcurve-merge -o %i) ]]
    if compgen -G "$jobs/testcurve-merge-*/complete.json" >/dev/null; then exit 2; fi
    i=0
    wait=()
    for id in "$@"; do
        [[ $id =~ ^[0-9]+$ ]]
        job=$(sacct -X -nP -u "$(id -un)" -j "$id" -o JobID,JobName%62,State)
        [[ $job == "$id|casl-phase3-testcurve$i|"* ]]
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
    /usr/bin/sbatch_wrapper "${deps[@]}" --partition=6240-36C-192G --job-name=casl-testcurve-merge \
        --nodes=1 --ntasks-per-node=1 --cpus-per-task=3 --time=00:45:00 --output="$jobs/%x-%j.log" \
        "$src/scripts/curve_join.sh" run "$src" "$@"
    exit
fi
[[ $1 == run && -n $SLURM_JOB_ID ]]
cd "$2"; shift 2
out=$jobs/testcurve-merge-$SLURM_JOB_ID
mkdir -p "$out"
cp revision.txt "$out/"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR="$out/.mpl"
exec "$root/envs/casl/bin/python" -u -m cognitive_ultrasound.curve_join "$out" "$@"
