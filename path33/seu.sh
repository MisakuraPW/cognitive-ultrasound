#!/usr/bin/env bash
# All new files on the NVMe volume. The dataset and locked networks remain read-only.
set -euo pipefail
umask 077
mode=$1 task=$2 rev=$3
[[ $rev =~ ^[a-f0-9]{40}$ ]]
owner=$(id -un)
fast="/seu_nvme/home/chenchuan/$owner/casl"
base="$fast/jobs/path33"
[[ $(realpath "$base") == "$base" ]]
cd "$base"
export TMPDIR="$base/tmp"
mkdir -p "$TMPDIR"
repo="$base/repo"
dir="$base/$task"
archive="$base/$rev.tar"
resources=(--gres=gpu:1)
case $task in
  moments|projection|readers|lens) limit=03:00:00;resources=() ;;
  echo|roll) limit=16:00:00 ;;
  cine-transport|cine-horizon) [[ -f "$repo/path33/cine.py" ]]; limit=10:00:00 ;;
  *) exit 20 ;;
esac
name=p33-$task
if [[ $mode == submit ]]; then
  part=$4
  if [[ $task == moments || $task == projection || $task == readers || $task == lens ]]; then
    [[ $part == 6126-24C-192G || $part == 6240-36C-192G ]]
    if [[ $task == projection || $task == readers ]]; then [[ -s "$base/moments/ok.json" ]]; fi
  else
    [[ $part =~ ^(gpuB|miggpuB|gpu-L20|gpu-A6000)$ ]]
  fi
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
  git -C "$repo" diff --quiet "$rev" -- path33
  deps=()
  if [[ $task == lens ]]; then
    [[ $# == 5 && $5 == 2128746 ]]
    grep -q 'Submitted batch job 2128746 ' "$base/echo.receipt"
    deps=("--dependency=afterok:$5" --kill-on-invalid-dep=yes)
  elif [[ $task == cine-* ]]; then
    [[ $# == 5 && $5 =~ ^[0-9]+$ ]]
    deps=("--dependency=afterok:$5" --kill-on-invalid-dep=yes)
  else
    [[ $# == 4 ]]
  fi
  exec 7>"$base/.submit"
  flock 7
  q=$(squeue -h -u "$owner" -o '%j')
  if [[ -e "$task.receipt" || -e "$dir" ]] || grep -Fxq "$name" <<<"$q"; then
    echo "already submitted $task" >&2; exit 4
  fi
  if [[ ! -s $archive ]]; then
    git -C "$repo" archive "$rev" path33 src mri31 meas27 meas28 tech30 configs/splits scripts/tue_files.csv > "$archive.tmp"
    mv "$archive.tmp" "$archive"
  fi
  sum=$(sha256sum "$archive"|cut -d' ' -f1)
  msg=$(/usr/bin/sbatch_wrapper --partition="$part" --nodes=1 --ntasks-per-node=1 \
    --cpus-per-task=3 "${resources[@]}" --job-name="$name" --time="$limit" \
    "${deps[@]}" --chdir="$base" --output="$base/%x-%j.log" \
    "$repo/path33/seu.sh" run "$task" "$rev" "$sum") || {
      echo "$msg" >&2; exit 5
    }
  printf '%s %s %s %s %s\n' "$rev" "$sum" "$part" "${deps[*]}" "$msg" | tee "$task.receipt"
  exit 0
fi
[[ $mode == run && -n ${SLURM_JOB_ID:?} ]]
echo "$4  $archive"|sha256sum -c -
mkdir -p "$dir"
exec 7>"$dir/.lock"
flock -n 7
[[ ! -e "$dir/ok.json" && ( ! -e "$dir/revision" || $(head -1 "$dir/revision") == "$rev" ) ]]
printf '%s\n%s\n%s\n%s\n' "$rev" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$4" > "$dir/revision"
shared="$HOME/casl"
export P33_REV="$rev" P33_ROOT="$shared/jobs" P33_FOLDER="$dir"
export P33_DATA="$fast/datasets/CASL-EchoNet-polar" P33_MR="$fast/jobs/mri31"
export HDF5_PLUGIN_PATH="$shared/envs/flow-zea018-jax0102/lib/python3.12/site-packages/hdf5plugin/plugins"
py="$shared/envs/fast-belief/bin/python"
export HOME="$dir/home" TMPDIR="$dir/tmp" XDG_CACHE_HOME="$dir/cache"
export TORCH_HOME="$dir/torch" NUMBA_CACHE_DIR="$dir/numba" TRITON_CACHE_DIR="$dir/triton" CUDA_CACHE_PATH="$dir/cuda"
export TORCHINDUCTOR_CACHE_DIR="$dir/inductor" MPLCONFIGDIR="$dir/mpl"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$dir/code"
cd "$dir/code"
tar xf "$archive"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LD_LIBRARY_PATH
if [[ $task == moments || $task == projection || $task == readers || $task == lens ]]; then
  export M27_ROOT="$shared/jobs/meas27"
  exec "$py" -u -m "path33.$task"
fi
exec "$py" -u -m path33.run "$task"
