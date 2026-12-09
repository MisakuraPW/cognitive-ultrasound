#!/usr/bin/env bash
set -euo pipefail

root=$(mktemp -d)
bin="$root/bin"
mkdir -p "$bin"
cat > "$bin/scontrol" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == show ]]; then
    printf 'JobId=1234 Requeue=%s Restarts=1 JobState=RUNNING\n' "$FAKE_REQUEUE"
else
    printf '%s %s\n' "$1" "$2" >> "$MOCK_DIR/requeue.log"
fi
EOF
cat > "$bin/date" <<'EOF'
#!/usr/bin/env bash
tag="$MOCK_DIR/tick"
if [[ -e $tag ]]; then printf '%s\n' "$FAKE_END"
else : > "$tag"; printf '1000\n'; fi
EOF
cat > "$bin/timeout" <<'EOF'
#!/usr/bin/env bash
exit "$FAKE_STATUS"
EOF
cat > "$bin/flock" <<'EOF'
#!/usr/bin/env bash
[[ $1 == -u && $2 == 8 ]]
EOF
chmod +x "$bin/"*
export SLURM_JOB_ID=1234 SLURM_JOB_END_TIME=2000
export PATH="$bin:$PATH"
run() {
    export MOCK_DIR="$root/$1" FAKE_STATUS=$2 FAKE_END=$3 FAKE_REQUEUE=$4
    mkdir "$MOCK_DIR"
    local status=0
    "$BASH" scripts/seu_student_segment.sh "$MOCK_DIR" unused || status=$?
    [[ $status == "$5" ]]
}
run success 0 1150 1 0
run exception 42 1100 1 42
run early124 124 1100 1 124
run segment_end 124 1401 1 0
run killed_at_deadline 137 1478 1 0
run disabled 0 1100 0 2
test ! -e "$root/success/requeue.log"
test ! -e "$root/exception/requeue.log"
test ! -e "$root/early124/requeue.log"
test ! -e "$root/disabled/requeue.log"
read -r got < "$root/segment_end/requeue.log"
[[ $got == 'requeue 1234' ]]
read -r got < "$root/killed_at_deadline/requeue.log"
[[ $got == 'requeue 1234' ]]
printf 'Slurm segment branches verified\n'
