#!/bin/bash -l
# One immutable source snapshot per git revision. No data or checkpoints in git.
set -eo pipefail
root=$HOME/casl
jobs=$root/jobs/acceleration
py=$root/envs/casl/bin/python
cuda=/seu_share/apps/cuda-12.8
if [[ $1 == submit ]]; then
    set -u
    stage=$2
    queue=$3
    rev=$4
    prior=${5:-}
    [[ $stage =~ ^(readout|innovation|blocks|seams|curve|testcurve[0-5]|testcurve-a6000-[0-5])$ && $queue =~ ^gpu-(L20|A6000)$ ]]
    [[ $rev =~ ^[0-9a-f]{40}$ && $(git rev-parse "$rev") == "$rev" ]]
    [[ -z $prior || $prior =~ ^[0-9]+$ ]]
    name=casl-phase3-$stage
    exec 9>"$root/runtime/$name.submit.lock"
    flock -n 9
    pending=$(squeue -u "$(id -un)" -h -n "$name" -o %i)
    [[ -z $pending ]] || { echo "active $pending"; exit 2; }
    if [[ -z $prior ]]; then
        if compgen -G "$jobs/phase3-$stage-*/complete.json" >/dev/null; then echo "already complete"; exit 2; fi
    else
        [[ $(cat "$jobs/phase3-$stage-$prior/revision.txt") == "$rev" && ! -f $jobs/phase3-$stage-$prior/complete.json ]]
    fi
    src=$root/runtime/phase3-$rev
    if [[ ! -d $src ]]; then
        tmp=$(mktemp -d "$root/runtime/phase3-stage.XXXXX")
        git archive "$rev" src configs scripts | tar xf - -C "$tmp"
        mkdir -p "$tmp/vendor" "$tmp/checkpoints"
        vendor=$(bash "$tmp/scripts/seu_student.sh" vendor "$root" "$PWD")
        ln -s "$vendor" "$tmp/vendor/casl"
        ln -s "$PWD/checkpoints/official" "$tmp/checkpoints/official"
        printf '%s\n' "$rev" > "$tmp/revision.txt"
        mv -T "$tmp" "$src"
    fi
    [[ $(cat "$src/revision.txt") == "$rev" ]]
    test -s "$src/checkpoints/official/config.json"
    module_name=${stage%[0-5]}
    if [[ $stage == testcurve-a6000-? ]]; then module_name=testcurve; fi
    test -s "$src/src/cognitive_ultrasound/phase3_$module_name.py"
    test -s "$jobs/flow-student-belief-fusion-ref-1977700/complete.json"
    cudnn=$("$py" "$src/scripts/seu_casl_cudnn.py" "$root")
    gitbin=$(type -P git)
    for g in "$root"/runtime/git/*/bin/git; do
        if [[ -x $g ]]; then gitbin=$g; break; fi
    done
    dep=()
    if [[ $stage == innovation ]]; then
        parent=$(sacct -j 2009130 -nXP -o JobID,JobName%60,State)
        [[ $parent == "2009130|casl-phase3-readout|"* ]]
        if [[ $parent != *COMPLETED* ]]; then
            [[ $parent == *RUNNING* || $parent == *PENDING* ]]
            dep=(--dependency=afterok:2009130)
        fi
    fi
    wall=01:30:00
    if [[ $stage == seams ]]; then wall=00:30:00; fi
    if [[ $stage == testcurve-a6000-? ]]; then [[ $queue == gpu-A6000 ]]; wall=10:00:00; fi
    if [[ $stage == testcurve? ]]; then [[ $queue == gpu-L20 ]]; wall=07:00:00; fi
    if [[ $stage == curve ]]; then wall=03:00:00; fi
    /usr/bin/sbatch_wrapper "${dep[@]}" --job-name="$name" --partition="$queue" --nodes=1 --ntasks-per-node=1 \
        --cpus-per-task=3 --gres=gpu:1 --time="$wall" --output="$jobs/%x-%j.log" \
        "$src/scripts/phase3_seu.sh" run "$stage" "$src" "$cudnn" "$gitbin" "$prior"
    exit
fi
[[ $1 == run && -n $SLURM_JOB_ID ]]
stage=$2
cd "$3"
out="$jobs/phase3-$stage-${6:-$SLURM_JOB_ID}"
mkdir -p "$out"
exec 8>"$out/.lock"
flock -n 8
cp revision.txt "$out/"
cat revision.txt
module load anaconda3-2024.10-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$root/envs/casl"
module load cuda-12.8
export CUDA_HOME="$cuda" CUDA_PATH="$cuda" PATH="$cuda/bin:$PATH:${5%/*}"
export LD_LIBRARY_PATH="$4:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$cuda"
export NVIDIA_TF32_OVERRIDE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 JAX_PLATFORMS=cuda KERAS_BACKEND=jax OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
data="/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar"
nvidia-smi --query-gpu=name,driver_version --format=csv
git --version
if [[ $stage == innovation ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$root/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.phase3_features "$out" "$data"
fi
if [[ $stage == testcurve-a6000-? ]]; then
    [[ $SLURM_JOB_PARTITION == gpu-A6000 ]]
    exec "$py" -u -m cognitive_ultrasound.phase3_testcurve "$out" "$data" "$PWD/checkpoints/official" "${stage: -1}" A6000
fi
if [[ $stage == testcurve? ]]; then exec "$py" -u -m cognitive_ultrasound.phase3_testcurve "$out" "$data" "$PWD/checkpoints/official" "${stage: -1}"; fi
exec "$py" -u -m "cognitive_ultrasound.phase3_$stage" "$out" "$data" "$PWD/checkpoints/official"
