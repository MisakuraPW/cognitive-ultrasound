#!/usr/bin/env bash
set -euo pipefail
umask 077
action=$1 task=$2 rev=$3
root="$HOME/casl"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
base="/seu_nvme/home/chenchuan/$(id -un)/casl/jobs/sector29"
[[ $rev =~ ^[a-f0-9]{40}$ && $task =~ ^[a-z0-9-]+$ ]]
gpu=()
case "$task" in
  tech|tue|tech-r*|tue-r*) cpus=4; module=native; limit=03:00:00 ;;
  pair-tech*|pair-tue*) cpus=2; module=paired; limit=01:00:00 ;;
  zea-tech*|zea-fund*|zea-harm*|zea-ray*) cpus=3; module=official; limit=12:00:00; gpu=(--gres=gpu:1) ;;
  *) exit 2 ;;
esac
name="s29-$task"
dir="$base/$task"
if [[ $action == submit ]]; then
  q=$4
  dep=()
  if [[ $module == paired ]]; then
    shift 4
    for id in "$@"; do [[ $id =~ ^[0-9]+$ ]]; done
    if (( $# )); then
      dep=("--dependency=afterok:$(IFS=:; echo "$*")" --kill-on-invalid-dep=yes)
    fi
  fi
  [[ $(git -C "$repo" rev-parse HEAD) == "$rev" && -f "$repo/sector/$module.py" ]]
  mkdir -p "$base"
  exec 7>"$base/.lock"; flock 7
  active=$(squeue -h -u "$(id -un)" -o '%j')
  if grep -Fxq "$name" <<<"$active" || [[ -e "$dir/ok.json" || -e "$base/$task.receipt" ]]; then
    echo "Already submitted: $task"; exit 3
  fi
  a="$base/$rev.tar"
  if [[ ! -s $a ]]; then
    git -C "$repo" archive "$rev" sector meas28 meas27 src scripts/seu_casl_cudnn.py > "$a.tmp"
    mv "$a.tmp" "$a"
  fi
  digest=$(sha256sum "$a" | cut -d' ' -f1)
  receipt=$(/usr/bin/sbatch_wrapper --partition="$q" --nodes=1 --ntasks-per-node=1 \
    --cpus-per-task=$cpus "${gpu[@]}" --job-name="$name" --time="$limit" \
    "${dep[@]}" --output="$base/%x-%j.log" "$repo/sector/seu.sh" run "$task" "$rev" "$digest") || {
      printf '%s\n' "$receipt" >&2
      exit 1
    }
  printf '%s %s %s %s\n' "$rev" "$q" "$digest" "$receipt" | tee "$base/$task.receipt"
  exit
fi
[[ $action == run && -n ${SLURM_JOB_ID:?} ]]
echo "$4  $base/$rev.tar" | sha256sum -c -
mkdir -p "$dir"
exec 7>"$dir/.lock"; flock -n 7
cd "$dir"
[[ ! -f revision || $(head -1 revision) == "$rev" ]]
printf '%s\n%s\n%s\n' "$rev" "$SLURM_JOB_ID" "$4" >revision
mkdir -p code; cd code; tar xf "$base/$rev.tar"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
flow="$root/envs/flow-zea018-jax0102"
export XDG_CACHE_HOME="$dir/cache" KERAS_HOME="$dir/keras" MPLCONFIGDIR="$dir/mpl" NUMBA_CACHE_DIR="$dir/numba" TMPDIR="$dir/tmp"
export ZEA_CACHE_DIR="$dir/cache/zea"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$KERAS_HOME" "$MPLCONFIGDIR"
export HDF5_PLUGIN_PATH="$flow/lib/python3.12/site-packages/hdf5plugin/plugins"
py="$flow/bin/python"
if [[ $module == official ]]; then
  export KERAS_BACKEND=jax
  source sector/gpu.sh
fi
echo "START $task $rev $(date -Iseconds)"
"$py" -u -m "sector.$module" "${task%%-r[0-9]*}" "$dir"
test -s "$dir/ok.json"
echo "SUCCESS $task $(date -Iseconds)"
