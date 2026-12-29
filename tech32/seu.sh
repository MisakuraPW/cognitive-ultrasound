#!/usr/bin/env bash
# Every allocation and artifact lives on the high-speed volume.
set -euo pipefail
umask 077
action=$1 task=$2 rev=$3
[[ $rev =~ ^[a-f0-9]{40}$ ]]
owner=$(id -un)
fast="/seu_nvme/home/chenchuan/$owner/casl/jobs"
base="$fast/tech32"
shared="$HOME/casl"
[[ -d "$fast" && $(realpath "$base") == "$base" ]]
cd "$base"
export TMPDIR="$base/tmp"
mkdir -p "$TMPDIR"
gpu=()
cpus=3
case "$task" in
  check|camus) limit=01:00:00 ;;
  report) limit=00:15:00 ;;
  *) [[ $task =~ ^(18|35)-[A-F]$ ]] || exit 2
     gpu=(--gres=gpu:1); limit=06:00:00 ;;
esac
name="t32-$task"
dir="$base/$task"
archive="$base/$rev.tar"
if [[ $action == submit ]]; then
  repo="$base/repo"
  queue=$4; shift 4
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
  git -C "$repo" diff --quiet "$rev" -- tech32/seu.sh
  deps=()
  if [[ $task == check || $task == camus || $task == report ]]; then
    [[ $queue == 6126-24C-192G || $queue == 6240-36C-192G ]]
    if [[ $task == check || $task == camus ]]; then
      [[ $# == 0 ]]
    else
      [[ $# == 12 ]]
    fi
  else
    [[ $queue =~ ^(gpuB|miggpuB|gpu-L20|gpu-A6000)(,(gpuB|miggpuB|gpu-L20|gpu-A6000))*$ ]]
    if [[ $task =~ -[EF]$ ]]; then [[ $# == 2 ]]; else [[ $# == 1 ]]; fi
  fi
  if (( $# )); then
    for id in "$@"; do [[ $id =~ ^[0-9]+$ ]]; done
    deps=("--dependency=afterok:$(IFS=:; echo "$*")" --kill-on-invalid-dep=yes)
  fi
  exec 7>"$base/.submit"
  flock 7
  current=$(squeue -h -u "$owner" -o '%j')
  if [[ -e "$base/$task.receipt" || -e "$dir" ]] || grep -Fxq "$name" <<<"$current"; then
    echo "Already submitted $task" >&2; exit 4
  fi
  if [[ ! -s $archive ]]; then
    git -C "$repo" archive "$rev" src meas27 meas28 tech30 tech32 configs/splits scripts/tue_files.csv > "$archive.tmp"
    mv "$archive.tmp" "$archive"
  fi
  hash=$(sha256sum "$archive" | cut -d' ' -f1)
  reply=$(/usr/bin/sbatch_wrapper --partition="$queue" --nodes=1 --ntasks-per-node=1 \
    --cpus-per-task="$cpus" "${gpu[@]}" --job-name="$name" --time="$limit" \
    "${deps[@]}" --chdir="$base" --output="$base/%x-%j.log" "$repo/tech32/seu.sh" run "$task" "$rev" "$hash") || {
      printf '%s\n' "$reply" >&2; exit 5
    }
  printf '%s %s %s %s %s\n' "$rev" "$queue" "$hash" "${deps[*]}" "$reply" | tee "$base/$task.receipt"
  exit
fi
[[ $action == run && -n ${SLURM_JOB_ID:?} ]]
echo "$4  $archive" | sha256sum -c -
mkdir -p "$dir"
exec 7>"$dir/.lock"; flock -n 7
[[ ! -e "$dir/ok.json" && ( ! -e "$dir/revision" || $(head -1 "$dir/revision") == "$rev" ) ]]
printf '%s\n%s\n%s\n%s\n' "$rev" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$4" > "$dir/revision"
export T32_REV="$rev" T32_CAMUS="$shared/datasets/CAMUS/CAMUS_public.zip" T32_WEIGHT="$shared/jobs/factor811/TD/gain/best.pt"
export TECH_DATA="$shared/datasets/Open-H-RF/Technion" TECH_CACHE="$fast/sector29/tech" M27_REV="d40ef31471b4636c0ebaca9ccdd0596536e563fe"
export HDF5_PLUGIN_PATH="$shared/envs/flow-zea018-jax0102/lib/python3.12/site-packages/hdf5plugin/plugins"
py="$shared/envs/fast-belief/bin/python"
export HOME="$dir/home" TMPDIR="$dir/tmp" XDG_CACHE_HOME="$dir/cache"
export TRITON_CACHE_DIR="$dir/triton" NUMBA_CACHE_DIR="$dir/numba" CUDA_CACHE_PATH="$dir/cuda"
export TORCH_HOME="$dir/torch" TORCHINDUCTOR_CACHE_DIR="$dir/inductor" MPLCONFIGDIR="$dir/mpl"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$dir/code"
cd "$dir/code"
tar xf "$archive"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LD_LIBRARY_PATH
echo "START $task $rev $SLURM_JOB_ID $dir $(date -Iseconds)"
if [[ $task == camus ]]; then
  "$py" -B -u -m tech32.camus "$dir"
else
  "$py" -B -u -m tech32.run "$task" "$dir"
fi
test -s "$dir/ok.json"
echo "SUCCESS $task $(date -Iseconds)"
