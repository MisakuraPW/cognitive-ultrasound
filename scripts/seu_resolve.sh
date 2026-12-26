#!/usr/bin/env bash
# Isolated snapshots and a lock per scientific arm. Submit only from a verified fast-forward.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
base="$root/jobs/resolve"
repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
tag=${2:?field task name}
[[ $tag =~ ^(warm|risk|gain)-(fresh|carry|detail|direct|through|empirical)-s[1-9][0-9]{0,8}$ ]]
arm=${tag%%-*}
suffix=${tag#*-}
job="resolve-$tag"
case "$1" in
    submit)
        partition=${3:?partition}
        resume=${4:-new}
        case "$partition" in
            gpu_4090D_low|gpu-L20|gpu-A6000|gpuB|gpu_4090D_low,gpuB,gpu-L20,gpu-A6000) ;;
            *) exit 2 ;;
        esac
        parent=${5:-none}
        if [[ $arm != warm ]]; then
            [[ $parent =~ ^[1-9][0-9]*$ && -f "$base/warm-$suffix-$parent/complete.json" ]]
        fi
        limit=24:00:00
        if [[ $arm == warm ]]; then
            # Same allocation continues with risk. Never submit a second risk job.
            limit=18:00:00
        fi
        spec=(--gres=gpu:1 --cpus-per-task=3 --time="$limit")
        mkdir -p "$root/runtime" "$base"
        exec 7>"$base/.$tag.lock"
        flock -n 7
        pending=$(squeue -u "$(id -un)" -h -o '%j')
        if grep -Fxq "$job" <<<"$pending"; then echo "Already queued: $job" >&2; exit 2; fi
        if [[ $arm == risk ]] && grep -Fxq "resolve-warm-$suffix" <<<"$pending"; then exit 2; fi
        rev=$(git -C "$repo" rev-parse --verify HEAD)
        if [[ $resume != new ]]; then
            [[ $resume =~ ^[1-9][0-9]*$ ]]
            original="$base/$tag-$resume"
            [[ -e "$original/revision.txt" && ! -e "$original/complete.json" ]]
            rev=$(cat "$original/revision.txt")
            [[ $rev =~ ^[0-9a-f]{40}$ ]]
        else
            for previous in "$base/$tag-"*/revision.txt; do
                if [[ -f "$previous" ]]; then
                    echo "Prior run: $previous. Resume that directory instead of duplicating." >&2
                    exit 2
                fi
            done
        fi
        archive="$root/runtime/resolve-$rev.tar"
        git -C "$repo" archive "$rev" src configs/splits scripts/seu_resolve.sh > "$archive.$$"
        mv -f "$archive.$$" "$archive"
        sha=$(sha256sum "$archive" | cut -d ' ' -f1)
        echo "RESOLVE_SUBMIT $job $rev $sha $resume"
        exec /usr/bin/sbatch_wrapper --job-name="$job" --partition="$partition" \
            --nodes=1 --ntasks-per-node=1 "${spec[@]}" --output="$base/%x-%j.log" \
            "$repo/scripts/seu_resolve.sh" run "$tag" "$rev" "$sha" "$resume" "$parent"
        ;;
    run)
        : "${SLURM_JOB_ID:?Slurm only}"
        rev=$3
        [[ $rev =~ ^[0-9a-f]{40}$ ]]
        archive="$root/runtime/resolve-$rev.tar"
        [[ $(sha256sum "$archive" | cut -d ' ' -f1) == "$4" ]]
        key=$5
        if [[ $key == new ]]; then key=$SLURM_JOB_ID; fi
        [[ $key =~ ^[1-9][0-9]*$ ]]
        out="$base/$tag-$key"
        mkdir -p "$out/runtime"
        exec 8>"$out/.run.lock"
        flock -n 8
        if [[ -e "$out/complete.json" ]]; then echo "Already complete"; exit 0; fi
        if [[ -e "$out/revision.txt" ]]; then
            [[ $(cat "$out/revision.txt") == "$rev" ]]
        else
            printf '%s\n' "$rev" > "$out/revision.txt"
        fi
        tar xf "$archive" -C "$out/runtime"
        cd "$out/runtime"
        data=${CASL_SEU_NVME_ROOT:-/seu_nvme/home/chenchuan/$(id -un)/casl}/datasets/CASL-EchoNet-polar
        [[ -d "$data/train" && -d "$data/test" && -d "$data/val" ]]
        export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        echo "RESOLVE_RUN job=$SLURM_JOB_ID rev=$rev data=$data output=$out"
        py="$root/envs/fast-belief/bin/python"
        args=()
        if [[ $arm != warm ]]; then
            args+=("$base/warm-$suffix-$6")
        fi
        index=("$root"/jobs/field/mechanism-*/lengths.json)
        if [[ ! -e "$out/lengths.json" && -f ${index[0]} ]]; then
            cp "${index[0]}" "$out/lengths.tmp"
            mv "$out/lengths.tmp" "$out/lengths.json"
        fi
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        if [[ $arm == warm ]]; then
            env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_resolve                 "$out" "$data" "${suffix%-s*}" "${suffix##*-s}" warm
            [[ -e "$out/complete.json" ]]
            "$root/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --snapshot "$archive" runtime "$4" || echo "ARCHIVE_WARNING $out" >&2
            # New process, independent output and lock, same immutable snapshot.
            exec bash "$out/runtime/scripts/seu_resolve.sh" run "risk-$suffix" "$rev" "$4" "$key" "$key"
        fi
        env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_resolve             "$out" "$data" "${suffix%-s*}" "${suffix##*-s}" "$arm" "${args[@]}"
        "$root/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --snapshot "$archive" runtime "$4" || echo "ARCHIVE_WARNING $out" >&2
        ;;
    *) exit 2 ;;
esac
