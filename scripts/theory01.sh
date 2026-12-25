#!/bin/bash
set -euo pipefail
cd "${1:?}"
base="$HOME/casl/jobs/theory01"
out="$base/$2-${SLURM_JOB_ID:?}"
mkdir "$out"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cp revision.txt "$out/"
cd "$out"
py="$HOME/casl/envs/fast-belief/bin/python"
case "$2" in
e0) env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.theory01_exact ;;
e1) env -u LD_LIBRARY_PATH "$py" -u -m cognitive_ultrasound.theory01_real \
    "/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar" \
    "$HOME/casl/jobs/localprobe/data-2077401" ;;
*) exit 2 ;;
esac
sha256sum ./* > "$out.sha256"
mv "$out.sha256" SHA256SUMS
echo THEORY01_OK "$out"
