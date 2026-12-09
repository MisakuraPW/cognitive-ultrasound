#!/usr/bin/env bash
# One logical model job may occupy several scheduler allocations.
set -euo pipefail

out=$1
shift
job=${SLURM_JOB_ID:?Expected a Slurm allocation}
[[ $job =~ ^[1-9][0-9]*$ ]]
control=$(command -v scontrol)
command -v timeout >/dev/null
record=$("$control" show job -o "$job")
read -r -a fields <<< "$record"
restart=${SLURM_RESTART_COUNT:-0}
deadline=${SLURM_JOB_END_TIME:-}
for item in "${fields[@]}"; do
    case $item in
        EndTime=*)
            if [[ ! $deadline =~ ^[0-9]+$ ]]; then
                deadline=$(date -d "${item#EndTime=}" +%s 2>/dev/null || true)
            fi ;;
        Restarts=*) restart=${item#Restarts=} ;;
    esac
done
[[ $restart =~ ^[0-9]+$ && $deadline =~ ^[0-9]+$ ]] || {
    printf 'Could not verify Slurm allocation deadline and restart count\n' >&2
    exit 2
}
[[ $record == *'Requeue=1 '* ]] || {
    printf 'Slurm did not enable requeue for this full student allocation\n' >&2
    exit 2
}
export SLURM_JOB_END_TIME=$deadline
reserve=600
started=$(date +%s)
remaining=$(( deadline-started-reserve ))
(( remaining >= 120 )) || { printf 'Insufficient time left in the current allocation\n' >&2; exit 2; }
mkdir -p -- "$out/segments"
segment="$out/segments/$job-$restart-$started.tsv"
printf 'start\t%s\tdeadline\t%s\tbudget_s\t%s\n' "$started" "$deadline" "$remaining" > "$segment"
printf 'CASL_SEGMENT_START job=%s restart=%s active_seconds=%s\n' "$job" "$restart" "$remaining"
rc=0
timeout --signal=TERM --kill-after=75s "${remaining}s" "$@" || rc=$?
ended=$(date +%s)
printf 'end\t%s\texit\t%s\n' "$ended" "$rc" >> "$segment"
if (( rc == 0 )); then
    printf 'CASL_SEGMENT_COMPLETED job=%s restart=%s\n' "$job" "$restart"
    exit 0
fi
# An ordinary exception or OOM remains a real error. A SIGKILL is a budget
# interruption only if it happens after the deadline armed by this wrapper.
if (( (rc != 124 && rc != 137) || ended+1 < started+remaining )); then
    exit "$rc"
fi
printf 'requeue_requested\t%s\n' "$ended" >> "$segment"
printf 'CASL_SEGMENT_REQUEUE job=%s restart=%s\n' "$job" "$restart"
# The timed child's process group is gone. Release the output-directory lock
# before Slurm starts another incarnation of this same job ID.
flock -u 8
"$control" requeue "$job"
