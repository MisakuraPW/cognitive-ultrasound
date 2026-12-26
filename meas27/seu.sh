#!/usr/bin/env bash
# Each named task is a separate, immutable allocation. Never overwrite a result.
set -euo pipefail
mode=$1; task=$2; rev=$3
[[ $rev =~ ^[0-9a-f]{40}$ && $task =~ ^[a-z0-9-]+$ ]]
root="$HOME/casl/jobs/meas27"
echo_root="/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar"
datasets="$HOME/casl/datasets"
name="m27-$task"
cpus=4; gpu=(); limit=03:00:00
case "$task" in
  inventory|echo) module=inputs ;;
  e7|e8|e7wide|e8wide|e8r) module=probes; cpus=6 ;;
  evidence) module=diagnose; cpus=6 ;;
  teaser) module=teaser; cpus=6 ;;
  mraudit|rfaudit) module=audit ;;
  rfpack|mrpack) module=transfer_data; cpus=6; limit=06:00:00 ;;
  rftrain*|mrtrain*|echotd*) module=transfer; cpus=3; gpu=(--gres=gpu:1); limit=12:00:00 ;;
  *) exit 2 ;;
esac
if [[ $mode == submit ]]; then
  repo=$(cd -- "$(dirname "$0")/.." && pwd -P)
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
  q=$4; mkdir -p "$root"
  case "$q-$cpus" in
    6240-36C-192G-[46]|6126-24C-192G-[46]|gpuB-3|miggpuB-3|gpu-L20-3|gpu-A6000-3|gpu_4090D_low-3|gpu_v100-3|gpu_v100_low-3) ;;
    *) exit 3 ;;
  esac
  exec 7>"$root/.submit"; flock 7
  active=$(squeue -u "$(id -un)" -h -o '%j')
  if grep -Fxq "$name" <<<"$active" || [[ -f "$root/$task.receipt" || -d "$root/$task" ]]; then
    echo "Refusing duplicate $name"; exit 4
  fi
  arc="$root/$rev.tar"
  if [[ ! -f "$arc" ]]; then
    git -C "$repo" archive "$rev" src configs/splits meas27 > "$arc.$$"
    mv "$arc.$$" "$arc"
  fi
  hash=$(sha256sum "$arc" | cut -d ' ' -f1)
  result=$(/usr/bin/sbatch_wrapper --job-name="$name" --partition="$q" \
      --nodes=1 --ntasks-per-node=1 --cpus-per-task="$cpus" "${gpu[@]}" --time="$limit" \
      --output="$root/%x-%j.log" "$repo/meas27/seu.sh" run "$task" "$rev" "$hash")
  printf '%s %s %s %s\n' "$task" "$rev" "$hash" "$result" | tee "$root/$task.receipt"
  exit
fi
[[ $mode == run && -n ${SLURM_JOB_ID:?} ]]
out="$root/$task"
[[ $(sha256sum "$root/$rev.tar" | cut -d ' ' -f1) == "$4" ]]
mkdir "$out"; mkdir "$out/run"; cd "$out/run"
tar xf "$root/$rev.tar"
printf '%s %s %s %s\n' "$rev" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$4" > "$out/revision"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export M27_ECHO="$echo_root" M27_EXTERNAL="$datasets" M27_ROOT="$root" M27_REV="$rev"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LD_LIBRARY_PATH
if [[ "$task" == rfpack* ]]; then
  export HDF5_PLUGIN_PATH="$HOME/casl/envs/flow-zea018-jax0102/lib/python3.12/site-packages/hdf5plugin/plugins"
fi
echo "START $task $rev $SLURM_JOB_ID $out $(date -Iseconds)"
"$HOME/casl/envs/fast-belief/bin/python" -u -m "meas27.$module" "$task" "$out"
test -s "$out/ok.json"
"$HOME/casl/envs/fast-belief/bin/python" -B -m cognitive_ultrasound.job_archive pack "$out" --marker ok.json --snapshot "$root/$rev.tar" run "$4" || echo "ARCHIVE_WARNING $out" >&2
echo "SUCCESS $task $(date -Iseconds)"
