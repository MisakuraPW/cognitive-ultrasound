#!/usr/bin/env bash
# CPU-only public data fetch or integrity check. Use the Slurm wrapper and personal SHARE.
set -euo pipefail
umask 077
root=${CASL_SEU_ROOT:-$HOME/casl}
case "${1:-}" in
  submit)
    repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
    source_name=$2; partition=$3
    [[ $source_name == fs || $source_name == technion || $source_name == tue || $source_name == verify ]]
    [[ $partition =~ ^[[:alnum:]_.-]+$ && $partition != normal_test ]]
    name="measurements-$source_name"
    dir="$root/jobs/data-prep"
    mkdir -p "$dir"
    exec 9>"$dir/.$name.submit.lock"
    flock -n 9
    existing=$(squeue -h -u "$(id -un)" -n "$name" -o "%i")
    if [[ -n $existing ]]; then
        printf 'ALREADY_SUBMITTED %s\n' "$existing"
        exit 0
    fi
    rev=$(git -C "$repo" rev-parse HEAD)
    [[ "$rev" =~ ^[0-9a-f]{40}$ ]]
    if [[ $source_name == verify ]]; then
        limits=00:40:00
    else
        limits=24:00:00
    fi
    /usr/bin/sbatch_wrapper --partition="$partition" --nodes=1 --ntasks-per-node=1 --cpus-per-task=2 \
      --time="$limits" --job-name="$name" --chdir="$repo" --output="$dir/$name-%j.log" \
      "$repo/scripts/seu_measurements.sh" run "$source_name" "$rev"
    ;;
  run)
    : "${SLURM_JOB_ID:?only in a submitted job}"
    name=$2; rev=$3
    out="$root/jobs/data-prep/measurements-$SLURM_JOB_ID"
    mkdir -p "$out" "$root/datasets"
    exec 8>"$root/jobs/data-prep/.measurements-$name.run.lock"
    flock -n 8
    git archive "$rev" scripts/fetch_measurements.py scripts/measurement_files.csv scripts/tue_files.csv | tar -x -C "$out"
    echo "$rev" > "$out/revision.txt"
    echo "MEASUREMENTS_BEGIN $name $rev $(hostname)"
    python="$root/envs/casl/bin/python"
    task="$out/scripts/fetch_measurements.py"
    export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    if [[ $name == verify ]]; then
        "$python" -B -u "$task" technion --root "$root/datasets" --verify --workers 2
        cd "$root/datasets"
        printf '%s\n' \
          '7bb4ae63acc9cae0dad6168843813d8e18bbcd2e11b8eb4440ecffafb0a2d4b5  CAMUS/CAMUS_public.zip' \
          '2490a271ca0f4440a2e3a621e5ab71c9906f3ee57f0acc0d3ecc6380e756fcd1  TED/TED_98_A4C.zip' | sha256sum --check
    elif [[ $name == tue ]]; then
        [[ $(realpath "$root/datasets") == /seu_share/* ]]
        "$python" -B -u "$task" tue --root "$root/datasets" --workers 12
    elif [[ $name == fs ]]; then
        "$python" -B -u "$task" fs --root "$root/datasets" --workers 48
    else
        "$python" -B -u "$task" "$name" --root "$root/datasets" --workers 4
    fi
    echo "MEASUREMENTS_OK $name"
    ;;
  *) exit 2 ;;
esac
