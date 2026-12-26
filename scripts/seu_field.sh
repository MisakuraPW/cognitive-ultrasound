#!/usr/bin/env bash
# Isolated snapshots and a lock per scientific arm. Submit only from a verified fast-forward.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
base="$root/jobs/field"
repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
tag=${2:?field task name}
case "$tag" in
    mechanism|controls|exact|spectrum|masklaw|historylaw) mode=cpu ;;
    histories-j*|count-j*|law-j*) mode=probe ;;
    choice-s*) mode=choice ;;
    pairs-s*) mode=pairs ;;
    fresh-s*|carry-s*|detail-s*|direct-s*|through-s*|empirical-s*) mode=gpu ;;
    *) echo "Unknown field arm $tag" >&2; exit 2 ;;
esac
case "$mode" in
    gpu|choice|pairs) [[ $tag =~ ^[a-z]+-s[1-9][0-9]{0,8}$ ]] ;;
    probe) [[ $tag =~ ^[a-z]+-j[1-9][0-9]{0,8}$ ]] ;;
esac
job="field-$tag"
case "$1" in
    submit)
        partition=${3:?partition}
        resume=${4:-new}
        if [[ $tag == masklaw || $tag == historylaw ]]; then
            for name in mechanism spectrum; do
                ready=("$base/$name-"*/complete.json)
                [[ ${#ready[@]} -eq 1 && -e ${ready[0]} ]]
            done
        fi
        if [[ $tag == historylaw ]]; then
            masks=("$base/"masklaw-*/complete.json)
            [[ ${#masks[@]} -eq 1 && -f ${masks[0]} ]]
        fi
        if [[ $mode == pairs ]]; then
            for name in fresh carry detail direct through; do
                ready=("$base/$name-s${tag##*-s}-"*/complete.json)
                [[ ${#ready[@]} -eq 1 && -e ${ready[0]} ]]
            done
        fi
        if [[ $mode == choice ]]; then
            for name in fresh carry detail direct through; do
                ready=("$base/$name-s${tag##*-s}-"*/locked.json)
                [[ ${#ready[@]} -eq 1 && -e ${ready[0]} ]]
            done
        fi
        if [[ $mode == probe ]]; then
            sources=("$base/"*-s[0-9]*-"${tag##*-j}")
            [[ ${#sources[@]} -eq 1 && -f ${sources[0]}/locked.json && -f ${sources[0]}/best.pt ]]
            [[ $tag != law-* || ( ${sources[0]##*/} != direct-* && ${sources[0]##*/} != empirical-* ) ]]
            if [[ $tag == histories-* ]]; then
                axes=("$base/"spectrum-*/complete.json)
                [[ -f ${axes[0]} && -f ${axes[0]%/*}/basis.npz ]]
            fi
        fi
        case "$mode:$partition" in
            choice:gpu_4090D_low|choice:gpu-L20|choice:gpu-A6000|choice:gpuB)
                spec=(--gres=gpu:1 --cpus-per-task=3 --time=02:00:00)
                [[ -f "$repo/src/cognitive_ultrasound/field_choice.py" ]] ;;
            probe:gpu_4090D_low|probe:gpu-L20|probe:gpu-A6000|probe:gpuB)
                spec=(--gres=gpu:1 --cpus-per-task=3 --time=04:00:00)
                [[ -f "$repo/src/cognitive_ultrasound/field_response.py" ]] ;;
            pairs:6126-24C-192G|pairs:6240-36C-192G) spec=(--cpus-per-task=1 --time=00:20:00) ;;
            cpu:6126-24C-192G|cpu:6240-36C-192G) spec=(--cpus-per-task=4 --time=01:00:00) ;;
            gpu:gpu_4090D_low|gpu:gpu-L20|gpu:gpu-A6000|gpu:gpuB)
                spec=(--gres=gpu:1 --cpus-per-task=3 --time=24:00:00)
                [[ -f "$repo/src/cognitive_ultrasound/field_train.py" ]] ;;
            *) echo "Wrong or unsupported partition" >&2; exit 2 ;;
        esac
        mkdir -p "$root/runtime" "$base"
        exec 7>"$base/.$tag.lock"
        flock -n 7
        pending=$(squeue -u "$(id -un)" -h -o '%j')
        if grep -Fxq "$job" <<<"$pending"; then echo "Already queued: $job" >&2; exit 2; fi
        rev=$(git -C "$repo" rev-parse --verify HEAD)
        if [[ $resume != new ]]; then
            [[ $resume =~ ^[1-9][0-9]*$ ]]
            original="$base/$tag-$resume"
            [[ -e "$original/revision.txt" && ! -e "$original/complete.json" ]]
            rev=$(cat "$original/revision.txt")
            [[ $rev =~ ^[0-9a-f]{40}$ ]]
        else
            for previous in "$base/$tag-"*/revision.txt; do
                if [[ -f "$previous" && $(cat "$previous") == "$rev" ]]; then
                    echo "Prior run: $previous. Resume that directory instead of duplicating." >&2
                    exit 2
                fi
            done
        fi
        archive="$root/runtime/field-$rev.tar"
        git -C "$repo" archive "$rev" src configs/splits > "$archive.$$"
        mv -f "$archive.$$" "$archive"
        sha=$(sha256sum "$archive" | cut -d ' ' -f1)
        echo "FIELD_SUBMIT $job $rev $sha $resume"
        exec /usr/bin/sbatch_wrapper --job-name="$job" --partition="$partition" \
            --nodes=1 --ntasks-per-node=1 "${spec[@]}" --output="$base/%x-%j.log" \
            "$repo/scripts/seu_field.sh" run "$tag" "$rev" "$sha" "$resume"
        ;;
    run)
        : "${SLURM_JOB_ID:?Slurm only}"
        rev=$3
        [[ $rev =~ ^[0-9a-f]{40}$ ]]
        archive="$root/runtime/field-$rev.tar"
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
        echo "FIELD_RUN job=$SLURM_JOB_ID rev=$rev data=$data output=$out"
        py="$root/envs/fast-belief/bin/python"
        if [[ $mode == pairs ]]; then
            exec env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_pairs \
                "$out" "${tag##*-s}"
        fi
        if [[ $mode == cpu ]]; then
            exec env -u LD_LIBRARY_PATH "$py" -u -m "cognitive_ultrasound.field_$tag" \
                "$out" "$data" "$SLURM_CPUS_PER_TASK"
        fi
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        if [[ $mode == choice ]]; then
            exec env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_choice \
                "$out" "$data" "${tag##*-s}"
        fi
        if [[ $mode == probe ]]; then
            exec env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_response \
                "$out" "$data" "${tag%-j*}" "${tag##*-j}"
        fi
        env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_train \
            "$out" "$data" "${tag%-s*}" "${tag##*-s}"
        "$root/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --snapshot "$archive" runtime "$4" || echo "ARCHIVE_WARNING $out" >&2
        ;;
    *) exit 2 ;;
esac
