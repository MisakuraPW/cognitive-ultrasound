#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?run through Slurm}"
root=${CASL_SEU_ROOT:-$HOME/casl}
py=${CASL_SEU_ENV:-$root/envs/casl}/bin/python
script="$root/runtime/summary-$1.py"
[[ $(sha256sum "$script" | cut -d ' ' -f1) == "$2" ]] || exit 2
shift 2
exec "$py" "$script" "$root/jobs/acceleration" "$@"
