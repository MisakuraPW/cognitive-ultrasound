#!/usr/bin/env bash
# Isolated snapshots and a lock per scientific arm. Submit only from a verified fast-forward.
set -euo pipefail
root=${CASL_SEU_ROOT:-"$HOME/casl"}
base="$root/jobs/resolve"
repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
tag=final-s811
job="resolve-$tag"
case "$1" in
    submit)
        mkdir -p "$root/runtime" "$base"
        exec 7>"$base/.$tag.lock"
        flock -n 7
        pending=$(squeue -u "$(id -un)" -h -o '%j')
        if grep -Fxq "$job" <<<"$pending" || compgen -G "$base/$tag-*/revision.txt"; then exit 2; fi
        rev=$(git -C "$repo" rev-parse --verify HEAD)
        [[ $rev == "${2:?published revision}" ]]
        archive="$root/runtime/resolve-$rev.tar"
        git -C "$repo" archive "$rev" src configs/splits > "$archive.$$"
        mv "$archive.$$" "$archive"
        sha=$(sha256sum "$archive" | cut -d ' ' -f1)
        echo "FINAL $rev $sha"
        exec /usr/bin/sbatch_wrapper --hold --dependency=afterok:2077551:2077537:2077545             --job-name="$job" --partition=gpu_4090D_low --nodes=1 --ntasks-per-node=1             --gres=gpu:1 --cpus-per-task=3 --time=04:00:00 --output="$base/%x-%j.log"             "$repo/scripts/seu_resolve_final.sh" run "$tag" "$rev" "$sha" new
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
        cp "$root/jobs/field/choice-s811-2077551/lengths.json" "$out/lengths.json"
        exec env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.field_final "$out" "$data"
        ;;
    *) exit 2 ;;
esac
