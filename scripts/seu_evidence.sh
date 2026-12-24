#!/usr/bin/env bash
# Frozen validation-only last-line diagnostic. No training, no test labels.
set -euo pipefail
root=$HOME/casl
base=$root/jobs/evidence
mkdir -p "$base"
src=${2:?source job}
[[ $src =~ ^[1-9][0-9]*$ ]]
sources=("$root/jobs/field/"*-s811-"$src")
[[ ${#sources[@]} == 1 && -s ${sources[0]}/locked.json && -s ${sources[0]}/best.pt ]]
folder=${sources[0]}
if [[ $1 == submit ]]; then
    part=$3
    rev=$4
    key=${5:-new}
    [[ $rev =~ ^[a-f0-9]{40}$ ]]
    git merge-base --is-ancestor "$rev" HEAD
    case "$part" in gpu-L20|gpu-A6000|gpuB|gpu_4090D_low|miggpuB) ;; *) exit 2 ;; esac
    job=ev-$src
    exec 7>"$base/.$src.lock"
    flock -n 7
    live=$(squeue -u "$(id -un)" -h -o "%j")
    if grep -Fxq "$job" <<<"$live"; then echo "already active"; exit 2; fi
    previous=("$base/$src-"*/)
    if [[ $key == new ]]; then
        if [[ -d ${previous[0]} ]]; then echo "review previous attempts"; exit 2; fi
    else
        [[ $key =~ ^[0-9]+$ && ! -e $base/$src-$key/complete.json ]]
        [[ $(cat "$base/$src-$key/revision") == "$rev" ]]
    fi
    git archive "$rev" src/cognitive_ultrasound configs/splits scripts/seu_evidence.sh > "$base/$rev.tar.$$"
    mv "$base/$rev.tar.$$" "$base/$rev.tar"
    sha=$(sha256sum "$base/$rev.tar" | cut -d' ' -f1)
    echo "EVIDENCE_SUBMIT $rev $src $sha $key"
    exec /usr/bin/sbatch_wrapper --partition="$part" --job-name="$job" --nodes=1 --ntasks-per-node=1 \
      --gres=gpu:1 --cpus-per-task=3 --time=02:00:00 --output="$base/%x-%j.log" \
      scripts/seu_evidence.sh run "$src" "$rev" "$sha" "$key"
fi
[[ $1 == run && -n ${SLURM_JOB_ID:?} ]]
rev=$3
key=$5
if [[ $key == new ]]; then key=$SLURM_JOB_ID; fi
out=$base/$src-$key
mkdir -p "$out"
cd "$out"
exec 8>.active
flock -n 8
[[ ! -e complete.json ]]
echo "$4  $base/$rev.tar" | sha256sum -c -
if [[ -f revision ]]; then [[ $(cat revision) == "$rev" ]]; else echo "$rev" > revision; fi
tar xf "$base/$rev.tar"
if [[ ! -f lengths.json ]]; then cp "$folder/lengths.json" lengths.json; fi
export PYTHONPATH=$PWD/src PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "$rev $folder $out"
exec env -u LD_LIBRARY_PATH "$root/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.field_evidence \
    "/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar" "$folder"
