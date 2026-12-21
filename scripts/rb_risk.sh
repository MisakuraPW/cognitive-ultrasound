#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?run through Slurm}"
root=${CASL_SEU_ROOT:-$HOME/casl}
data=${CASL_SEU_NVME_ROOT:-/seu_nvme/home/chenchuan/$(id -un)/casl}/datasets/CASL-EchoNet-polar
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
test -d "$data/test"
exec bash scripts/seu_acceleration.sh "${2:-flow-student-belief-rb-risk}" "$root" "$data" "$root/envs/casl/bin/python" "$1"
