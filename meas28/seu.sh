#!/usr/bin/env bash
# Keep each attempt and its exact source tree distinct from meas27.
set -euo pipefail
umask 077
mode=$1; task=$2; rev=$3
[[ $rev =~ ^[0-9a-f]{40}$ && $task =~ ^[a-z0-9-]+$ ]]
root="$HOME/casl/jobs/meas28"
name="m28-$task"
cpus=3; gpu=(--gres=gpu:1); limit=08:00:00
case "$task" in
  techpack|tuepack) module=acoustics; cpus=4; gpu=(); limit=04:00:00 ;;
  mri-lock|mri-replay) module=mrbench ;;
  tech-*|tue-*|mri-policy-*) module=experiment ;;
  *) exit 2 ;;
esac
if [[ $mode == submit ]]; then
  repo=$(cd -- "$(dirname "$0")/.." && pwd -P)
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" && -s "$repo/meas28/$module.py" ]]
  q=$4; mkdir -p "$root"
  case "$q-$cpus" in
    6240-36C-192G-4|6126-24C-192G-4|gpuB-3|miggpuB-3|gpu-L20-3|gpu-A6000-3) ;;
    *) exit 3 ;;
  esac
  shift 4
  dep=()
  if (( $# )); then
    for id in "$@"; do [[ "$id" =~ ^[0-9]+$ ]]; done
    dep=("--dependency=afterok:$(IFS=:; echo "$*")")
  fi
  exec 7>"$root/.submit"; flock 7
  active=$(squeue -u "$(id -un)" -h -o '%j')
  if grep -Fxq "$name" <<<"$active" || [[ -e "$root/$task.receipt" || -d "$root/$task" ]]; then
    echo "Refusing duplicate $name"; exit 4
  fi
  arc="$root/$rev.tar"
  if [[ ! -f "$arc" ]]; then
    git -C "$repo" archive "$rev" src configs/splits meas27 meas28 scripts/tue_files.csv > "$arc.$$"
    mv "$arc.$$" "$arc"
  fi
  hash=$(sha256sum "$arc" | cut -d ' ' -f1)
  result=$(/usr/bin/sbatch_wrapper --job-name="$name" --partition="$q" \
      --nodes=1 --ntasks-per-node=1 --cpus-per-task="$cpus" "${gpu[@]}" "${dep[@]}" --time="$limit" \
      --output="$root/%x-%j.log" "$repo/meas28/seu.sh" run "$task" "$rev" "$hash")
  printf '%s %s %s %s %s %s\n' "$task" "$rev" "$hash" "$q" "${dep[*]}" "$result" | tee "$root/$task.receipt"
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
export M27_EXTERNAL="$HOME/casl/datasets" M27_ROOT="$HOME/casl/jobs/meas27" M27_REV="$rev" M28_ROOT="$root"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LD_LIBRARY_PATH
export HDF5_PLUGIN_PATH="$HOME/casl/envs/flow-zea018-jax0102/lib/python3.12/site-packages/hdf5plugin/plugins"
py="$HOME/casl/envs/fast-belief/bin/python"
echo "START $task $rev $SLURM_JOB_ID $out $(date -Iseconds)"
"$py" -u -m "meas28.$module" "$task" "$out"
test -s "$out/ok.json"
"$py" -B -m cognitive_ultrasound.job_archive pack "$out" --marker ok.json --snapshot "$root/$rev.tar" run "$4" || echo "ARCHIVE_WARNING $out" >&2
echo "SUCCESS $task $(date -Iseconds)"
