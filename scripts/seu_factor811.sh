#!/usr/bin/env bash
# Only these eight cells. The Base input is a read-only import, never resumed in place.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
base="$root/jobs/factor811"
old=1720a5817c81dd6451413b471acd3dd8252586a8
prior="$root/jobs/resolve"
case "${2:?arm}" in
    Base|T|D|P|TD|TP|DP|TDP) arm=$2 ;;
    *) exit 2 ;;
esac
job="fg811-$arm"
out="$base/$arm"
check() {
    [[ $(sha256sum "$1" | cut -d ' ' -f1) == "$2" ]] || { echo "SHA mismatch $1" >&2; exit 3; }
}
case "$1" in
submit|resume)
    repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
    rev=${3:?revision}
    partition=${4:?partition}
    case "$partition" in
        gpu_4090D_low|gpuB|gpu-A6000|gpu-L20) ;;
        *) exit 2 ;;
    esac
    [[ $rev =~ ^[0-9a-f]{40}$ && $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
    mkdir -p "$base" "$root/runtime"
    exec 7>"$base/.submit"
    flock -n 7
    pending=$(squeue -u "$(id -un)" -h -o '%j')
    if grep -Fxq "$job" <<<"$pending"; then echo "Already pending $job"; exit 2; fi
    if [[ $1 == submit ]]; then
        [[ ! -e "$out" && ! -e "$base/$job.receipt" ]]
    else
        [[ -f "$base/$job.receipt" && ! -e "$out/summary.json" ]]
        grep -Fq "$rev" "$base/$job.receipt"
    fi
    archive="$root/runtime/factor811-$rev.tar"
    if [[ ! -f "$archive" ]]; then
        git -C "$repo" archive "$rev" src configs/splits scripts/seu_factor811.sh > "$archive.$$"
        mv "$archive.$$" "$archive"
    fi
    sha=$(sha256sum "$archive" | cut -d ' ' -f1)
    limit=24:00:00
    if [[ $arm == Base ]]; then
        limit=09:00:00
        check "$root/runtime/resolve-$old.tar" a4c58b6d588a3a8e77fb45119b3c6c667eb4491e594e9787f78809fd4c25fc56
        check "$prior/gain-fresh-s811-2077545/latest.pt" 1218c68758931d768df8ecf050027d19287ac37a7b14657f522b96f3d80578a9
    fi
    result=$(/usr/bin/sbatch_wrapper --job-name="$job" --partition="$partition" \
        --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=3 --time="$limit" \
        --output="$base/%x-%j.log" "$repo/scripts/seu_factor811.sh" run "$arm" "$rev" "$sha")
    printf '%s %s %s %s\n' "$job" "$rev" "$sha" "$result" | tee -a "$base/$job.receipt"
    ;;
run)
    : "${SLURM_JOB_ID:?Slurm only}"
    rev=$3
    archive="$root/runtime/factor811-$rev.tar"
    check "$archive" "$4"
    mkdir -p "$out"/{runtime,warm,gain}
    exec 8>"$out/.lock"
    flock -n 8
    if [[ -e "$out/revision.txt" ]]; then [[ $(cat "$out/revision.txt") == "$rev" ]]; fi
    export FACTOR_START=$(date +%s)
    printf '%s\t%s\t%s\t%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$FACTOR_START" "$rev" >> "$out/allocations.tsv"
    echo "$rev" > "$out/revision.txt"
    tar xf "$archive" -C "$out/runtime"
    cd "$out/runtime"
    data=${CASL_SEU_NVME_ROOT:-/seu_nvme/home/chenchuan/$(id -un)/casl}/datasets/CASL-EchoNet-polar
    [[ -d "$data/train" && -d "$data/test" && -d "$data/val" ]]
    export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    unset LD_LIBRARY_PATH
    py="$root/envs/fast-belief/bin/python"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    echo "FACTORS job=$SLURM_JOB_ID arm=$arm rev=$rev out=$out"
    current=$PYTHONPATH
    parent="$out/warm"
    mode="fresh_$arm"
    if [[ $arm == Base ]]; then
        mode=fresh
        original="$prior/gain-fresh-s811-2077545"
        parent="$prior/warm-fresh-s811-2077537"
        check "$root/runtime/resolve-$old.tar" a4c58b6d588a3a8e77fb45119b3c6c667eb4491e594e9787f78809fd4c25fc56
        mkdir -p "$out/legacy"
        tar xf "$root/runtime/resolve-$old.tar" -C "$out/legacy"
        if [[ ! -e "$out/gain/import.json" ]]; then
            cp "$original"/{latest.pt,best.pt,validation-best.csv,protocol.json,revision.txt,lengths.json,history.csv,hardware-2077545.json,calibration-2077545.json} "$out/gain/"
            check "$out/gain/latest.pt" 1218c68758931d768df8ecf050027d19287ac37a7b14657f522b96f3d80578a9
            check "$out/gain/best.pt" 0c4a6df9100a62926bf8810ba5ae34ea6cef3cc298899d40359f73b492315705
            check "$out/gain/protocol.json" ba88886054523e708a9ba578d765828b8fbd39e364fec70db697d5f28ee601ca
            "$py" -u -m cognitive_ultrasound.field_factorial verify "$out/gain"
        fi
        cd "$out/legacy"
        export PYTHONPATH="$PWD/src"
    else
        for phase in warm gain; do
            echo "$rev" > "$out/$phase/revision.txt"
            cp "$prior/gain-fresh-s811-2077545/lengths.json" "$out/$phase/lengths.json"
        done
        if [[ ! -e "$parent/complete.json" ]]; then
            "$py" -u -m cognitive_ultrasound.field_resolve "$parent" "$data" "$mode" 811 warm
        fi
    fi
    if [[ ! -e "$out/gain/complete.json" ]]; then
        "$py" -u -m cognitive_ultrasound.field_resolve "$out/gain" "$data" "$mode" 811 gain "$parent"
    fi
    cd "$out/runtime"
    export PYTHONPATH="$current"
    "$py" -u -m cognitive_ultrasound.field_factorial report "$base" "$arm"
    exec 9>"$base/.summary"
    flock 9
    "$py" -u -m cognitive_ultrasound.field_factorial summarize "$base"
    flock -u 9
    "$py" -B -m cognitive_ultrasound.job_archive pack "$out/gain" || echo "ARCHIVE_WARNING $out/gain" >&2
    "$root/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --snapshot "$archive" runtime "$4" --marker summary.json || echo "ARCHIVE_WARNING $out" >&2
    ;;
*) exit 2 ;;
esac
