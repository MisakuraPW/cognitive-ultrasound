#!/usr/bin/env bash
set -euo pipefail
stage=${2:?common e2 e6}
case "$stage" in
  common) cores=8; hours=02 ;;
  e2) cores=8; hours=06 ;;
  e6) cores=6; hours=04 ;;
  *) exit 2 ;;
esac
root=$HOME/casl/jobs/theory26/e2e6
rev=${3:?commit}
[[ $rev =~ ^[0-9a-f]{40}$ ]]
snap=$root/snapshots/$rev
export LAW_ROOT=$root/$rev LAW_SHA=$rev
cd "$snap"
[[ $(cat .revision) == "$rev" ]]
if [[ $1 == submit ]]; then
    part=$4
    case "$part" in 6240-36C-192G|6126-24C-192G|7495-128C-384G) ;; *) exit 2 ;; esac
    mkdir -p "$LAW_ROOT"
    exec 8>"$root/.$stage.lock"
    flock -n 8
    job="t26q-$stage"
    jobs=$(squeue -u "$USER" -h -o "%j")
    if grep -Fxq "$job" <<<"$jobs" || compgen -G "$LAW_ROOT/$job-*.log" >/dev/null; then
        echo "review existing allocation or output"; exit 2
    fi
    flags=()
    if [[ $stage != common ]]; then
        [[ $5 =~ ^[0-9]+$ ]]
        flags=(--hold --dependency="afterok:$5")
    fi
    exec /usr/bin/sbatch_wrapper --job-name="$job" --partition="$part" --nodes=1 --ntasks-per-node=1 \
      --cpus-per-task="$cores" --time="$hours:00:00" --output="$LAW_ROOT/%x-%j.log" "${flags[@]}" \
      "$snap/theory26/seu.sh" run "$stage" "$rev"
fi
[[ $1 == run && -n ${SLURM_JOB_ID:?} ]]
export PYTHONPATH=$snap/src PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export POLAR_DATA=/seu_nvme/home/chenchuan/$(id -un)/casl/datasets/CASL-EchoNet-polar
echo "THEORY26 $stage $rev $SLURM_JOB_ID $LAW_ROOT"
if [[ $stage != common ]]; then test -s "$LAW_ROOT/cache/ready.json"; fi
exec env -u LD_LIBRARY_PATH "$HOME/casl/envs/fast-belief/bin/python" -u "$snap/theory26/$stage.py"
