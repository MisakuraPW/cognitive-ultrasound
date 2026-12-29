#!/usr/bin/env bash
set -euo pipefail
umask 077
action=$1 task=$2 rev=$3
[[ $rev =~ ^[a-f0-9]{40}$ ]]
u=$(id -un)
base="/seu_nvme/home/chenchuan/$u/casl/jobs/mri31"
repo="$base/repo"
shared="$HOME/casl"
[[ $(realpath "$base") == "$base" && -d "$repo" ]]
cd "$base"
dir="$base/$task"
name="m31-$task"
arc="$base/$rev.tar"
mkdir -p "$base/tmp"
export TMPDIR="$base/tmp"
gpu=(); cores=3; limit=24:00:00
case "$task" in
 pack) cores=6; limit=02:00:00 ;;
 report|probe) gpu=(--gres=gpu:1); limit=06:00:00 ;;
 clock) gpu=(--gres=gpu:1); limit=04:00:00 ;;
 transport|redraw|horizon|horizon-open) gpu=(--gres=gpu:1); limit=3-00:00:00 ;;
 cycle|plain|phase-now|phase-full|seg-now|seg-full|beat-full) gpu=(--gres=gpu:1); limit=3-00:00:00 ;;
 mixed|past|pilot|joint|wide|point|blind|geom|pair) gpu=(--gres=gpu:1) ;;
 *) exit 2 ;;
esac
if [[ $action == submit ]]; then
  q=$4; shift 4
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
  git -C "$repo" diff --quiet "$rev" -- mri31/seu.sh
  if (( ${#gpu[@]} )); then
    [[ $q =~ ^(miggpuB|gpuB|gpu-L20|gpu-A6000)$ && -f "$repo/mri31/run.py" && -s "$base/pack/ok.json" ]]
    if [[ $task == report ]]; then [[ $# == 9 && -f "$repo/mri31/report.py" ]]; fi
    if [[ $task == probe ]]; then [[ $# == 4 && -f "$repo/mri31/probe.py" ]]; fi
  else
    [[ $q =~ ^(6126-24C-192G|6240-36C-192G)$ ]]
  fi
  if [[ $task == pack ]]; then [[ $# == 0 ]]; fi
  case "$task" in
    transport|redraw|horizon|horizon-open)
      [[ $# == 0 && -s "$repo/mri31/transport.py" && -s "$repo/mri31/run_transport.py" ]]
      [[ $(sha256sum "$base/pack/index.json" | cut -d' ' -f1) == 7319781253f33f21bb5a679394013006ae18279e3ae46b138568ef0172948123 ]]
      ;;
    clock|cycle|plain|phase-now|phase-full|seg-now|seg-full|beat-full)
      [[ -s "$base/wide/lock.json" && -s "$base/wide/best.pt" && -f "$repo/mri31/run_cycle.py" ]]
      if [[ $task == phase-* || $task == seg-* || $task == beat-full ]]; then
        [[ -s "$base/cycle/lock.json" || $# -gt 0 ]]
      fi
      ;;
  esac
  deps=()
  if (( $# )); then
    for id in "$@"; do [[ $id =~ ^[0-9]+$ ]]; done
    deps=("--dependency=afterok:$(IFS=:; echo "$*")" --kill-on-invalid-dep=yes)
  fi
  exec 7>"$base/.submit"; flock 7
  active=$(squeue -h -u "$u" -o '%j')
  if [[ -e "$base/$task.receipt" || -e "$dir" ]] || grep -Fxq "$name" <<<"$active"; then
     echo "already scheduled $task" >&2; exit 4
  fi
  if [[ ! -s $arc ]]; then
    git -C "$repo" archive "$rev" mri31 meas27 src > "$arc.tmp"
    mv "$arc.tmp" "$arc"
  fi
  hash=$(sha256sum "$arc" |cut -d' ' -f1)
  reply=$(/usr/bin/sbatch_wrapper --partition="$q" --nodes=1 --ntasks-per-node=1 \
     --cpus-per-task="$cores" "${gpu[@]}" --job-name="$name" --time="$limit" \
     "${deps[@]}" --chdir="$base" --output="$base/%x-%j.log" "$repo/mri31/seu.sh" run "$task" "$rev" "$hash") || {
        printf '%s\n' "$reply" >&2;exit 5
     }
  printf '%s %s %s %s %s\n' "$rev" "$q" "$hash" "${deps[*]}" "$reply" |tee "$base/$task.receipt"
  exit
fi
[[ $action == run && -n ${SLURM_JOB_ID:?} ]]
echo "$4  $arc" |sha256sum -c -
mkdir -p "$dir"
exec 7>"$dir/.lock"; flock -n 7
[[ ! -e "$dir/ok.json" && ( ! -e "$dir/revision" || $(head -1 "$dir/revision") == "$rev" ) ]]
printf '%s\n%s\n%s\n%s\n' "$rev" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$4" > "$dir/revision"
py="$shared/envs/fast-belief/bin/python"
export M31_DATA="$shared/datasets" M31_REV="$rev" M31_BASE="$base"
export HOME="$dir/home" TMPDIR="$dir/tmp" XDG_CACHE_HOME="$dir/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR" TORCH_HOME="$dir/torch" CUDA_CACHE_PATH="$dir/cuda" TRITON_CACHE_DIR="$dir/triton"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$dir/code"
cd "$dir/code"
tar xf "$arc"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset LD_LIBRARY_PATH
echo "START $task $rev $SLURM_JOB_ID $dir $(date -Iseconds)"
if [[ $task == pack ]]; then
  "$py" -B -u -m mri31.pack "$dir"
elif [[ $task == report ]]; then
  "$py" -B -u -m mri31.report "$dir"
elif [[ $task == probe ]]; then
  "$py" -B -u -m mri31.probe "$dir"
elif [[ $task =~ ^(transport|redraw|horizon|horizon-open)$ ]]; then
  "$py" -B -u -m mri31.run_transport "$task" "$dir"
elif [[ $task =~ ^(clock|cycle|plain|phase-now|phase-full|seg-now|seg-full|beat-full)$ ]]; then
  "$py" -B -u -m mri31.run_cycle "$task" "$dir"
else
  "$py" -B -u -m mri31.run "$task" "$dir"
fi
test -s "$dir/ok.json"
echo "SUCCESS $task $(date -Iseconds)"
