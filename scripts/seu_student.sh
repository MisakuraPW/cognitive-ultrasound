#!/usr/bin/env bash
set -euo pipefail

if [[ $1 == vendor ]]; then
    root=$2
    source=$3/vendor/casl
    casl=5f57aba668eb34054b8ced817c666b7d18a51ca2
    zea=192c0bbd4e89061c38048048673beadcb8723a82
    directory="$root/runtime/pristine-upstream"
    mkdir -p -- "$directory"
    clean="$directory/casl-$casl-zea-$zea"
    (
        flock -x 9
        if [[ ! -d $clean ]]; then
            stage=$(mktemp -d "$directory/stage.XXXXXX")
            git clone --local --no-hardlinks --no-checkout -q "$source" "$stage/casl" >&2
            git -C "$stage/casl" checkout --detach -q "$casl" >&2
            git clone --local --no-hardlinks --no-checkout -q "$source/zea" "$stage/casl/zea" >&2
            git -C "$stage/casl/zea" checkout --detach -q "$zea" >&2
            mv -T -- "$stage/casl" "$clean"
            rmdir -- "$stage"
        fi
        [[ $(git -C "$clean" rev-parse HEAD) == "$casl" ]]
        [[ $(git -C "$clean/zea" rev-parse HEAD) == "$zea" ]]
        git -C "$clean" diff --quiet HEAD --ignore-submodules
        git -C "$clean/zea" diff --quiet HEAD --ignore-submodules
        test -s "$clean/ulsa/agent.py"
    ) 9>"$clean.lock"
    printf '%s\n' "$clean"
    exit
fi

task=$1
root=$2
data=$3
jax_python=$4
torch_python=$5
out=$6
start=$SECONDS
jobs="$root/jobs/acceleration"
common=(--data "$data" --jobs "$jobs" --checkpoint "$PWD/checkpoints/official")
casl=("$jax_python" -u -m cognitive_ultrasound.student_casl)
student=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_train)
report=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_report)

if [[ $task == flow-student-teacher ]]; then
    exec "${casl[@]}" teacher "${common[@]}" --output "$out"
fi

if [[ $task =~ ^flow-student-([abc]-(small|large))-([1-9][0-9]*)$ ]]; then
    candidate=${BASH_REMATCH[1]}
    teacher="$jobs/flow-student-teacher-${BASH_REMATCH[3]}"
    args=(--candidate "$candidate" --teacher "$teacher" --output "$out")
    "${student[@]}" curve --data "$data" "${args[@]}"
    "${casl[@]}" curve "${common[@]}" --teacher "$teacher" --output "$out"
    "${student[@]}" develop --data "$data" "${args[@]}"
    "${casl[@]}" develop "${common[@]}" --teacher "$teacher" --output "$out"
    export CASL_STUDENT_STAGE_SECONDS=$(( SECONDS-start ))
    exec "${report[@]}" develop "${args[@]}"
fi

[[ $task =~ ^flow-student-confirm-([1-9][0-9]*)$ ]]
teacher="$jobs/flow-student-teacher-${BASH_REMATCH[1]}"
selected="$out/shortlisted.tsv"
"$jax_python" - "$teacher" > "$selected.tmp" <<'PY'
import json,sys
from pathlib import Path
from cognitive_ultrasound.student_protocol import CANDIDATES, verified_teacher
from cognitive_ultrasound.preparation.common import digest
from cognitive_ultrasound.provenance import sha256

root=Path(sys.argv[1])
locked=json.loads((root/"shortlist.json").read_text())
assert locked["teacher"]==digest(verified_teacher(root))
assert 1<=len(locked["shortlisted"])<=2
seen=set()
for item in locked["shortlisted"]:
    candidate=item["candidate"]
    assert candidate in CANDIDATES and candidate not in seen
    model=locked["models"][candidate]
    folder=Path(model["folder"])
    weight=folder/"selected.pt"
    assert sha256(weight)==model["model_sha"]
    assert sha256(folder/"development.json")==model["results_sha"]
    print(candidate,weight,sep="\t")
    seen.add(candidate)
PY
mv -f -- "$selected.tmp" "$selected"
while IFS=$'\t' read -r candidate weight; do
    target="$out/$candidate"
    args=(--candidate "$candidate" --teacher "$teacher" --output "$target")
    "${student[@]}" confirm --data "$data" --weight "$weight" "${args[@]}"
    "${casl[@]}" confirm "${common[@]}" --teacher "$teacher" --output "$target"
    CASL_STUDENT_STAGE_SECONDS=$(( SECONDS-start )) "${report[@]}" confirm "${args[@]}"
done < "$selected"

"$jax_python" - "$out" <<'PY'
import sys
from pathlib import Path
from cognitive_ultrasound.preparation.common import atomic_json, read_json
from cognitive_ultrasound.provenance import sha256
from cognitive_ultrasound.student_protocol import report_bundle

out=Path(sys.argv[1])
models=[]
files=[]
for line in (out/"shortlisted.tsv").read_text().splitlines():
    name,_=line.split("\t",1)
    root=out/name
    receipt=read_json(root/"complete.json")
    assert sha256(root/"confirmation.json")==receipt["result_sha256"]
    models.append(receipt)
    files.extend([f"{name}/confirmation.json",f"{name}/case_pairs.csv"])
atomic_json(out/"confirmation_index.json",dict(models=models))
report_bundle(out,["confirmation_index.json",*files])
atomic_json(out/"complete.json",dict(models=models,archive_sha256=sha256(out/"analysis.tar.gz")))
PY
