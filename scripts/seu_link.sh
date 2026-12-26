#!/usr/bin/env bash
# Isolated snapshots and a lock per scientific arm. Submit only from a verified fast-forward.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
base="$root/jobs/link"
repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
tag=${2:?field task name}
[[ $tag =~ ^(means|centers|rank)-([1-9][0-9]*)$ ]]
arm=${BASH_REMATCH[1]}
parent=${BASH_REMATCH[2]}
choice="$root/jobs/field/choice-s811-$parent"
job="link-$tag"
case "$1" in
    submit)
        partition=${3:?partition}
        resume=${4:-new}
        case "$partition" in
            gpu_4090D_low|gpu-L20|gpu-A6000|gpuB|gpu_4090D_low,gpuB,gpu-L20,gpu-A6000) ;;
            *) exit 2 ;;
        esac
        limit=12:00:00
        spec=(--gres=gpu:1 --cpus-per-task=3 --time="$limit")
        if [[ ! -f "$choice/complete.json" || ! -f "$choice/result.json" ]]; then
            identity=$(squeue -h -u "$(id -un)" -j "$parent" -o '%i %j %T')
            [[ $identity == "$parent field-choice-s811 PENDING" || $identity == "$parent field-choice-s811 RUNNING" ]]
            # Inspect actual scheduler dependency and identity before scontrol release.
            spec+=(--hold "--dependency=afterok:$parent")
        fi
        mkdir -p "$root/runtime" "$base"
        exec 7>"$base/.$tag.lock"
        flock -n 7
        pending=$(squeue -u "$(id -un)" -h -o '%j')
        if grep -Fxq "$job" <<<"$pending"; then echo "Already queued: $job" >&2; exit 2; fi
        rev=$(git -C "$repo" rev-parse --verify "${5:-HEAD}^{commit}")
        git -C "$repo" merge-base --is-ancestor "$rev" HEAD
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
        archive="$root/runtime/link-$rev.tar"
        git -C "$repo" archive "$rev" src configs/splits scripts/seu_link.sh > "$archive.$$"
        mv -f "$archive.$$" "$archive"
        sha=$(sha256sum "$archive" | cut -d ' ' -f1)
        echo "LINK_SUBMIT $job $rev $sha $resume"
        exec /usr/bin/sbatch_wrapper --job-name="$job" --partition="$partition" \
            --nodes=1 --ntasks-per-node=1 "${spec[@]}" --output="$base/%x-%j.log" \
            "$repo/scripts/seu_link.sh" run "$tag" "$rev" "$sha" "$resume"
        ;;
    run)
        : "${SLURM_JOB_ID:?Slurm only}"
        [[ -f "$choice/complete.json" && -f "$choice/result.json" ]]
        rev=$3
        [[ $rev =~ ^[0-9a-f]{40}$ ]]
        archive="$root/runtime/link-$rev.tar"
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
        [[ -d "$data/train" && -d "$data/val" ]]
        export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        echo "LINK_RUN job=$SLURM_JOB_ID rev=$rev choice=$choice output=$out"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        env -u LD_LIBRARY_PATH "$root/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.field_link_fit "$out" "$data" "$choice" "$arm"
        "$root/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --snapshot "$archive" runtime "$4" || echo "ARCHIVE_WARNING $out" >&2
        ;;
    *) exit 2 ;;
esac
