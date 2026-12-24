#!/usr/bin/env bash
# One frozen submission, no CASL checkout, pretrained model or teacher archive.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
logs="$root/jobs/acceleration"
case "$1" in
    submit)
        partition=${2:?supply GPU partition}
        case "$partition" in gpu_4090D_low|gpu-L20|gpu-A6000|gpuB|gpu_v100) ;; *) exit 2 ;; esac
        repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
        revision=$(git -C "$repo" rev-parse --verify HEAD)
        mkdir -p "$logs" "$root/runtime"
        exec 7>"$root/runtime/native-submit.lock"
        flock -n 7
        pending=$(squeue -u "$(id -un)" -h -o '%j' | grep -x 'casl-native-belief' || true)
        if [[ -n $pending ]]; then echo "Native belief is already in the queue" >&2; exit 2; fi
        archive="$root/runtime/native-$revision.tar"
        git -C "$repo" archive "$revision" src configs/student_1024.yaml configs/splits/split.yaml > "$archive.$$"
        mv -f "$archive.$$" "$archive"
        sha=$(sha256sum "$archive" | cut -d ' ' -f1)
        resume=${3:-new}
        if [[ $resume != new ]]; then
            [[ $resume =~ ^[1-9][0-9]*$ ]]
            orig="$logs/native-belief-$resume"
            [[ $(cat "$orig/revision.txt") == "$revision" && ! -e "$orig/complete.json" ]]
        fi
        printf 'native_revision=%s archive=%s\n' "$revision" "$sha"
        exec /usr/bin/sbatch_wrapper --job-name=casl-native-belief --partition="$partition" \
            --time=12:00:00 --nodes=1 --ntasks-per-node=1 --cpus-per-task=3 --gres=gpu:1 \
            --output="$logs/%x-%j.log" "$repo/scripts/seu_native_belief.sh" run "$revision" "$sha" "$resume"
        ;;
    run)
        : "${SLURM_JOB_ID:?Slurm only}"
        rev=$2
        [[ $rev =~ ^[0-9a-f]{40}$ ]]
        archive="$root/runtime/native-$rev.tar"
        [[ $(sha256sum "$archive" | cut -d ' ' -f1) == "$3" ]]
        key=$4
        if [[ $key == new ]]; then key=$SLURM_JOB_ID; fi
        out="$logs/native-belief-$key"
        mkdir -p "$out/runtime"
        exec 8>"$out/.run.lock"
        flock -n 8
        if [[ -f "$out/complete.json" ]]; then echo "Already complete"; exit 0; fi
        if [[ -e "$out/revision.txt" ]]; then
            [[ $(cat "$out/revision.txt") == "$rev" ]]
        else
            printf '%s\n' "$rev" > "$out/revision.txt"
        fi
        tar xf "$archive" -C "$out/runtime"
        data=${CASL_SEU_NVME_ROOT:-/seu_nvme/home/chenchuan/$(id -un)/casl}/datasets/CASL-EchoNet-polar
        [[ -d "$data/train" && -d "$data/test" && -d "$data/val" ]]
        cd "$out/runtime"
        export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 MPLBACKEND=Agg
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        printf 'job=%s revision=%s output=%s\n' "$SLURM_JOB_ID" "$rev" "$out"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        exec env -u LD_LIBRARY_PATH "$root/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.native_train "$out" "$data"
        ;;
    *) exit 2 ;;
esac
