#!/bin/bash
set -euo pipefail
base=$HOME/casl/jobs/localprobe
mkdir -p "$base"
if [[ $1 == submit ]]; then
  rev=$(git rev-parse HEAD)
  [[ $rev == "$4" ]]
  git archive "$rev" scripts/localprobe.sh src/cognitive_ultrasound configs/splits > "$base/$rev.tar.tmp$$"
  mv "$base/$rev.tar.tmp$$" "$base/$rev.tar"
  spec=(--cpus-per-task=8)
  if [[ $3 == gpu* || $3 == mig* ]]; then spec=(--cpus-per-task=3 --gres=gpu:1); fi
  exec /usr/bin/sbatch_wrapper --job-name="lp-$2" --partition="$3" --nodes=1 --ntasks-per-node=1 "${spec[@]}" --time=02:00:00 --output="$base/%x-%j.log" scripts/localprobe.sh run "$2" "$rev" "$(sha256sum "$base/$rev.tar"|cut -d' ' -f1)" "${5:-0}"
fi
out=$base/$2-${SLURM_JOB_ID:?}
mkdir "$out"
cd "$out"
echo "$3" > revision
echo "$4  $base/$3.tar" | sha256sum -c -
tar xf "$base/$3.tar"
export PYTHONPATH=$PWD/src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
echo "$PWD $3 $2 $5"
exec env -u LD_LIBRARY_PATH "$HOME/casl/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.localprobe_$2 /seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar "$base/data-$5"
