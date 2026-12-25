#!/usr/bin/env bash
# Run this file from the exact git archive, without modifying the shared checkout.
set -euo pipefail
base="$HOME/casl/jobs/theory5"
arm=${2:?reference or regions}
revision=${3:?published commit}
[[ $arm == reference || $arm == regions ]]
[[ $revision =~ ^[0-9a-f]{40}$ ]]
root="$base/snapshots/$revision"
cache="$HOME/casl/jobs/localprobe/data-2077401"
name="theory5-$arm"
if [[ $1 == submit ]]; then
    cd "$root"
    [[ $(cat REVISION) == "$revision" ]]
    sha256sum -c SHA256SUMS --quiet
    exec 7>"$base/.$arm.lock"
    flock -n 7
    pending=$(squeue -u "$(id -un)" -h -o '%j')
    if grep -Fxq "$name" <<<"$pending" || compgen -G "$base/$arm-*/protocol.json" >/dev/null ||
       [[ -e "$base/$arm.submitted" ]]; then echo "Already submitted $name"; exit 2; fi
    if [[ $arm == reference ]]; then
        [[ -f "$cache/ready.json" && -f "$cache/locked.json" ]]
    fi
    /usr/bin/sbatch_wrapper --job-name="$name" --partition=6240-36C-192G \
        --nodes=1 --ntasks-per-node=1 --cpus-per-task=6 --time=02:00:00 \
        --output="$base/%x-%j.log" "$root/scripts/theory5.sh" run "$arm" "$revision" \
        | tee "$base/$arm.receipt"
    grep -q 'Submitted batch job' "$base/$arm.receipt"
    cp "$base/$arm.receipt" "$base/$arm.submitted"
    exit 0
fi
[[ $1 == run && -n ${SLURM_JOB_ID:?} ]]
cd "$root"
[[ $(cat REVISION) == "$revision" ]]
sha256sum -c SHA256SUMS --quiet
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
data="/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar"
out="$base/$arm-$SLURM_JOB_ID"
mkdir "$out"
echo "E5 $revision $arm $SLURM_JOB_ID $out"
exec env -u LD_LIBRARY_PATH "$HOME/casl/envs/fast-belief/bin/python" -u \
    -m cognitive_ultrasound.theory5 "$arm" "$data" "$cache" "$out" "$revision"
