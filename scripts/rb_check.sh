#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?run as CPU job}"
root=${CASL_SEU_ROOT:-$HOME/casl}
outputs="$root/jobs/acceleration"
out="$outputs/rb-audit-$SLURM_JOB_ID"
repo="$root/cognitive-ultrasound"
mkdir -p "$out"
rev=$1
shift
git -C "$repo" show "$rev:scripts/rb_protocol.py" > "$out/rb_protocol.py"
printf '%s\n' "$rev" > "$out/revision.txt"
inputs=()
for id in "$@"; do
    [[ $id =~ ^[1-9][0-9]*$ ]]
    candidates=("$outputs"/flow-student-belief-rb-*-"$id")
    [[ ${#candidates[@]} == 1 && -s ${candidates[0]}/complete.json ]]
    inputs+=("${candidates[0]}")
done
test ${#inputs[@]} -gt 0
"${CASL_SEU_ENV:-$root/envs/casl}/bin/python" "$out/rb_protocol.py" --out "$out" "${inputs[@]}"
cd "$out"
sha256sum revision.txt rb_protocol.py uniform.csv missing.csv > SHA256SUMS
cat SHA256SUMS
