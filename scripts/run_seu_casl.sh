#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd -P)
root=${CASL_SEU_ROOT:-$HOME/casl}

usage() {
    printf '%s\n' \
        'Usage:' \
        '  bash scripts/run_seu_casl.sh submit field-{mechanism,controls,exact,spectrum,masklaw,historylaw,VARIANT-sSEED,choice-sSEED,pairs-sSEED,histories-jID,count-jID,law-jID}[-resume-JOB_ID] partition' \
        '  bash scripts/run_seu_casl.sh submit native-belief[-resume-JOB_ID] partition' \
        '  bash scripts/run_seu_casl.sh submit measurements-{fs,technion,verify} cpu_partition' \
        '  bash scripts/run_seu_casl.sh submit TASK [partition]' \
        '  Tasks: data-prep cpu-check gpu-smoke bf-env bf-smoke bf-train seqdiff-smoke seqdiff-train seqdiff-resume-JOB_ID accel-compare' \
        '         bf-core seqdiff-core bf-core-resume-JOB_ID seqdiff-core-resume-JOB_ID accel-core-test' \
        '         bf-core-after-ENV_JOB_ID accel-core-test-after-BF_JOB_ID' \
        '         delay-recon delay-recon-resume-JOB_ID' \
        '         flow-env flow-compare flow-compare-after-ENV_JOB_ID flow-compare-resume-JOB_ID' \
        '         sequence-belief sequence-belief-resume-JOB_ID' \
        '         echolvfm-assets' \
        '         transfer-pretrained[-after-ASSET_ID] transfer-random[-after-ASSET_ID]' \
        '         drift-{control,long,residual,adaptive,combined}-PRETRAINED_ID-RANDOM_ID' \
        '         casl-flow-handoff casl-flow-handoff-resume-JOB_ID casl-flow-handoff-reuse-JOB_ID' \
        '         flow-attribution flow-attribution-resume-JOB_ID' \
        '         belief-cache belief-evolution belief-motion belief-equation belief-external flow-student-belief-{probe,f1,f2,m7,predict,policy,coupled,paired500,evolve,cross,memory,calibrate,extra,response,hset-{update,score,particles,structured,joint,fixed}}' \
        '         flow-student-teacher flow-student-{a,b,c}-{small,large}-TEACHER_ID' \
        '         flow-student-confirm-TEACHER_ID or append -resume-JOB_ID to these student tasks' \
        '         flow-student-v2-teacher flow-student-v2-{a,b,c}-{small,large}-TEACHER_ID' \
        '         flow-student-v2-confirm-TEACHER_ID flow-student-v2-diagnostic' \
        '         flow-student-full-teacher flow-student-full-{a-small,a-large,b-small,c-small}-TEACHER_ID' \
        '         flow-student-1024-teacher flow-student-1024-{a-small,a-large,b-small,c-small,existing}-TEACHER_ID' \
        '  bash scripts/run_seu_casl.sh status JOB_ID' \
        '  bash scripts/run_seu_casl.sh logs JOB_ID' \
        'Defaults: 6126-24C-192G for CPU jobs, gpu-L20 for the one-GPU smoke test.'
}

case ${1:-help} in
    submit)
        if (( $# < 2 || $# > 3 )); then usage >&2; exit 2; fi
        task=$2
        dependency=()
        if [[ $task =~ ^field-(mechanism|controls|exact|spectrum|masklaw|historylaw|[a-z]+-[sj][1-9][0-9]*)(-resume-([1-9][0-9]*))?$ ]]; then
            exec bash "$repo/scripts/seu_field.sh" submit "${BASH_REMATCH[1]}" "${3:?supply partition}" "${BASH_REMATCH[3]:-new}"
        fi
        if [[ $task =~ ^measurements-(fs|technion|verify)$ ]]; then
            exec bash "$repo/scripts/seu_measurements.sh" submit "${BASH_REMATCH[1]}" "${3:?supply CPU partition}"
        fi
        if [[ $task =~ ^native-belief(-resume-([1-9][0-9]*))?$ ]]; then
            exec bash "$repo/scripts/seu_native_belief.sh" submit "${3:?supply GPU partition}" "${BASH_REMATCH[2]:-new}"
        fi
        if [[ $task =~ ^flow-student-belief-rb-inc-([shmvj])-([1-9][0-9]*)$ ]]; then
            id=${BASH_REMATCH[2]}
            parent=flow-student-belief-rb-swaps
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-$parent|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/$parent-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Swap bank unavailable $row" >&2; exit 2 ;;
            esac
        fi
        # Limit independent replay groups to two chains without reserving a GPU.
        if [[ $task == flow-student-belief-rb-std-* && -n ${RB_STD_AFTER:-} ]]; then
            [[ $RB_STD_AFTER =~ ^[1-9][0-9]*$ ]] || exit 2
            row=$(sacct -X -u "$(id -un)" -j "$RB_STD_AFTER" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$RB_STD_AFTER|casl-flow-student-belief-rb-std-"* ]] || exit 2
            case "${row##*|}" in
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterany:$RB_STD_AFTER") ;;
                COMPLETED|FAILED|TIMEOUT|CANCELLED*) ;;
                *) echo "Cannot verify pacing job $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task == flow-student-belief-rb-std-gaps ]]; then
            parent=flow-student-belief-rb-blind
            row=$(sacct -X -u "$(id -un)" -j 2036194 -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "2036194|casl-$parent|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/$parent-2036194/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING)
                    deps=afterok:2036194
                    if (( ${#dependency[@]} )); then deps+=",afterany:$RB_STD_AFTER"; fi
                    dependency=(--dependency="$deps" --kill-on-invalid-dep=yes) ;;
                *) echo "Unavailable blind selection $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-rt-(scoref|localf|jumpw|jumpf|lastw|lastf|spreadf)-([1-9][0-9]*)$ ]]; then
            arm=${BASH_REMATCH[1]}
            id=${BASH_REMATCH[2]}
            parent=flow-student-belief-rb-matched-$arm
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-$parent|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/$parent-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Matched checkpoint unavailable $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task == flow-student-belief-rb-online ]]; then
            id=2027840
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-flow-student-belief-rb-cold-flow|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/flow-student-belief-rb-cold-flow-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Flow cold start unavailable $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-choose-(geom|belief)-([1-9][0-9]*)$ ]]; then
            id=${BASH_REMATCH[2]}
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-flow-student-belief-rb-choose-labels|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/flow-student-belief-rb-choose-labels-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-test-(locked|lag[01]|(b1|b2|b2i|b2d|b2u|bs|bset)-(811|2718))$ ]]; then
            id=2026924
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-flow-student-belief-rb-testbank|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/flow-student-belief-rb-testbank-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Bank not available $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-back[01]$ ]]; then
            id=2023154
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-flow-student-belief-rb-live|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/flow-student-belief-rb-live-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Bank not available $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-mem-(bwmem|bmum|bupmem|bfmem)-(811|2718)$ ]]; then
            id=2017729
            row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
            [[ $row == "$id|casl-flow-student-belief-rb-membank|"* ]] || exit 2
            case "${row##*|}" in
                COMPLETED) test -s "$root/jobs/acceleration/flow-student-belief-rb-membank-$id/complete.json" ;;
                PENDING|RUNNING|CONFIGURING|COMPLETING) dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Bank not available $row" >&2; exit 2 ;;
            esac
        fi
        if [[ $task =~ ^flow-student-belief-rb-x[abmn]$ || $task == flow-student-belief-rb-long-* ]]; then
            case "$task" in
                *-long-*) ids=(2016847) ;;
                *-xb) ids=(2016437 2016442 2016443 2016444 2016445) ;;
                *-xm) ids=(2016448 2016449) ;;
                *-xn) ids=(2016446 2016447) ;;
                *-xa) ids=(2016506) ;;
            esac
            pending=()
            for id in 2016504 "${ids[@]}"; do
                row=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%72,State)
                [[ $row == "$id|casl-flow-student-belief-rb-"* ]] || exit 2
                case "${row##*|}" in
                    PENDING|RUNNING|CONFIGURING|COMPLETING) pending+=("$id") ;;
                    COMPLETED) : ;;
                    *) echo "Parent not ready: $row" >&2; exit 2 ;;
                esac
            done
            if (( ${#pending[@]} )); then
                ids=$(IFS=:; echo "${pending[*]}")
                dependency=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
            fi
        fi
        if [[ $task =~ ^flow-student-belief-rb-(diff|b1|b2|b2u|bs|bset|bwmem|bfmem|nw|nfm)-([1-9][0-9]*)$ ]]; then
            id=${BASH_REMATCH[2]}
            rec=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%64,State)
            case "$rec" in
                "$id|casl-flow-student-belief-rb-cache|COMPLETED") test -s "$root/jobs/acceleration/flow-student-belief-rb-cache-$id/complete.json" ;;
                "$id|casl-flow-student-belief-rb-cache|PENDING"|"$id|casl-flow-student-belief-rb-cache|RUNNING"|"$id|casl-flow-student-belief-rb-cache|CONFIGURING"|"$id|casl-flow-student-belief-rb-cache|COMPLETING")
                    dependency=(--dependency="afterok:$id" --kill-on-invalid-dep=yes) ;;
                *) echo "Invalid acquisition bank $rec" >&2; exit 2 ;;
            esac
        fi
        if [[ $task == belief-pairs ]]; then
            dependency=(--dependency=afterok:1977746:1977747:1977748 --kill-on-invalid-dep=yes)
        fi
        if [[ $task == flow-student-belief-fusion-stress ]]; then
            dependency=(--dependency=afterok:1977746:1977747:1977748:1978013 --kill-on-invalid-dep=yes)
        fi
        if [[ $task == flow-student-belief-fusion-final ]]; then
            [[ ${3:-} == gpu-A6000 ]] || exit 2
            git -C "$repo" show HEAD:src/cognitive_ultrasound/fusion_final.py | grep '^CHOICE=(' >/dev/null || {
                echo 'No single test winner locked in the submitted revision' >&2
                exit 2
            }
        fi
        if [[ $task == belief-fusion ]]; then
            dependency=(--dependency=afterok:1977700:1977746:1977747:1977748:1977750:1977752 --kill-on-invalid-dep=yes)
        fi
        if [[ $task =~ ^(bf-core|accel-core-test|flow-compare|transfer-pretrained|transfer-random)-after-([1-9][0-9]*)$ ]]; then
            task=${BASH_REMATCH[1]}
            parent_id=${BASH_REMATCH[2]}
            case $task in
                bf-core) parent_name=casl-bf-env ;;
                flow-compare) parent_name=casl-flow-env ;;
                transfer-*) parent_name=casl-echolvfm-assets ;;
                *) parent_name=casl-bf-core ;;
            esac
            history=$(sacct -X -u "$(id -un)" -j "$parent_id" -nP --format=JobIDRaw,JobName%32,State)
            prefix="$parent_id|$parent_name|"
            case $history in
                "${prefix}RUNNING"|"${prefix}PENDING"|"${prefix}CONFIGURING"|"${prefix}COMPLETING")
                    dependency=(--dependency="afterok:$parent_id" --kill-on-invalid-dep=yes)
                    printf 'Wait for successful %s job %s\n' "$parent_name" "$parent_id"
                    ;;
                "${prefix}COMPLETED")
                    printf '%s job %s already completed\n' "$parent_name" "$parent_id"
                    ;;
                *)
                    printf 'No active or successful %s job %s owned by this account\n' "$parent_name" "$parent_id" >&2
                    exit 2
                    ;;
            esac
        fi
        if [[ $task == flow-student-belief-fusion-history || $task == flow-student-belief-fusion-expand2 ]]; then
            parents=(1977700)
            if [[ $task == *-expand2 ]]; then parents+=(1977984); fi
            active=()
            for id in "${parents[@]}"; do
                history=$(sacct -nXP -u "$(id -un)" -j "$id" -o State)
                case $history in
                    COMPLETED) ;;
                    PENDING|RUNNING|CONFIGURING|COMPLETING) active+=("$id") ;;
                    *) echo "Inactive parent $id $history" >&2; exit 2 ;;
                esac
            done
            if (( ${#active[@]} )); then
                ids=$(IFS=:; echo "${active[*]}")
                dependency=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
            fi
        fi
        if [[ $task =~ ^flow-student-belief-fusion-(continue1|real[12]|dist[12]|expand)$ ]]; then
            parents=(1977700)
            if [[ $task == *-expand ]]; then parents+=(1977710); fi
            for id in "${parents[@]}"; do
                name=ref
                if [[ $id == 1977710 ]]; then name=pilot; fi
                history=$(sacct -X -u "$(id -un)" -j "$id" -nP --format=JobIDRaw,JobName%64,State)
                prefix="$id|casl-flow-student-belief-fusion-$name|"
                case $history in
                    "${prefix}COMPLETED"|"${prefix}PENDING"|"${prefix}RUNNING"|"${prefix}CONFIGURING"|"${prefix}COMPLETING") ;;
                    *) echo "Invalid fusion parent $id $history" >&2; exit 2 ;;
                esac
            done
            ids=$(IFS=:; echo "${parents[*]}")
            dependency=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
        fi
        if [[ $task =~ ^drift-(control|long|residual|adaptive|combined)-([1-9][0-9]*)-([1-9][0-9]*)$ ]]; then
            active=()
            parents=("${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}")
            names=(casl-transfer-pretrained casl-transfer-random)
            for i in 0 1; do
                parent_id=${parents[i]}
                prefix="$parent_id|${names[i]}|"
                history=$(sacct -X -u "$(id -un)" -j "$parent_id" -nP --format=JobIDRaw,JobName%64,State)
                case $history in
                    "${prefix}COMPLETED") ;;
                    "${prefix}RUNNING"|"${prefix}PENDING"|"${prefix}CONFIGURING"|"${prefix}COMPLETING")
                        active+=("$parent_id") ;;
                    *) printf 'Missing viable parent %s for %s\n' "${names[i]}" "$task" >&2; exit 2 ;;
                esac
            done
            if (( ${#active[@]} )); then
                ids=$(IFS=:; printf '%s' "${active[*]}")
                dependency=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
            fi
        fi
        if [[ $task == flow-student-* && $task != *-resume-* ]]; then
            student_prefix=flow-student
            if [[ $task == flow-student-v2-* ]]; then student_prefix=flow-student-v2; fi
            if [[ $task == flow-student-full-* ]]; then student_prefix=flow-student-full; fi
            if [[ $task == flow-student-1024-* ]]; then student_prefix=flow-student-1024; fi
            if [[ $task =~ ^flow-student-belief-rb-(pmem|umem)$ || $task == flow-student-belief-rb-swaps || ( $task == flow-student-belief-rb-inc-* && ${parent:-} == flow-student-belief-rb-swaps ) ]]; then
                test -s "$root/jobs/acceleration/flow-student-belief-rb-cold-flow-2027840/selected.json"
            elif [[ $task =~ ^flow-student-belief-rb-std-(read811|read2718|multi|extend|dual|refine|classic|classicfix|density|cover|ages|gaps|cold|direct)$ ]]; then
                test -s "$root/jobs/acceleration/flow-student-belief-rb-cold-flow-2027840/selected.json"
            elif [[ $task == flow-student-belief-rb-rt-* && -n ${parent:-} ]]; then
                :
            elif [[ $task =~ ^flow-student-belief-rb-matched-(jumpw|jumpf|scoref|lastw|lastf|localf|spreadf)$ ]]; then
                # Independent cold start. No teacher archive or FM weights for jumpw.
                if [[ $task != *-jumpw && $task != *-lastw ]]; then
                    test -s "$root/jobs/acceleration/flow-student-belief-rb-cold-flow-2027840/selected.json"
                    test -s "$root/jobs/acceleration/flow-student-1024-a-large-1937651-1937654/selected.pt"
                fi
            elif [[ $task =~ ^flow-student-belief-(rb-(diff|b1|b2|b2u|bs|bset|bwmem|bfmem|nw|nfm)-[1-9][0-9]*|rb-cache|rb-tail|rb-live|rb-multi-(w|fm|hist|corr)-(811|2718)|rb-choose-(geom|belief)-[1-9][0-9]*|rb-choose-base|rb-choose-labels|rb-cold-(analytic|flow)|rb-extend-(bwmem|bfmem)-(811|2718)|rb-hot|rb-feedback-(w|fm|joint|plain)|rb-dual-(carry|predict|w)-(811|2718)|rb-blind|rb-age|rb-cover|rb-online|rb-density|rb-cross|rb-testbank|rb-test-(locked|lag[01]|(b1|b2|b2i|b2d|b2u|bs|bset)-(811|2718))|rb-null-(nw|nfm)|rb-back[01]|rb-membank|rb-mem-(bwmem|bmum|bupmem|bfmem)-(811|2718)|rb-long-(b1|b2|b2i|b2d|b2u|bwmem|bfmem)|rb-extra|rb-x[abmn]|decision|local-correct|adapt-(f0|f2)|recon-(check|audit)|probe|f1|f2|m7|predict|policy|coupled|paired500|evolve|cross|memory|calibrate|extra|response|fusion-(pilot|expand)|fusion-(continue1|real[12]|dist[12])|fusion-engine|fusion-(pilot2|graph)|fusion-(expand2|history)|fusion-final|fusion-long|fusion-projection|fusion-margin|fusion-stress|fusion-ref|hset-(update|score|particles|structured|joint|fixed))$ ]]; then
                test -s "$root/jobs/acceleration/flow-student-1024-a-large-1937651-1937654/selected.pt"
                test -s "$root/jobs/acceleration/flow-student-1024-teacher-1937651/complete.json"
            elif [[ $task == "$student_prefix-teacher" || $task == flow-student-v2-diagnostic ]]; then
                :
            elif [[ ${task#"$student_prefix"-} =~ ^([abc]-(small|large)|confirm|existing)-([1-9][0-9]*)$ ]]; then
                parent_id=${BASH_REMATCH[3]}
                kind=${BASH_REMATCH[1]}
                if [[ $student_prefix == flow-student-full && ! $kind =~ ^(a-small|a-large|b-small|c-small)$ ]]; then
                    usage >&2; exit 2
                fi
                if [[ $student_prefix == flow-student-1024 && ! $kind =~ ^(a-small|a-large|b-small|c-small|existing)$ ]] ||
                   [[ $student_prefix != flow-student-1024 && $kind == existing ]]; then
                    usage >&2; exit 2
                fi
                teacher_dir="$root/jobs/acceleration/$student_prefix-teacher-$parent_id"
                prefix="$parent_id|casl-$student_prefix-teacher|"
                # The completed receipt also supports a successful resume of the original cache.
                if [[ -s $teacher_dir/complete.json ]]; then
                    if [[ $kind == confirm ]]; then
                        test -s "$teacher_dir/shortlist.json"
                    fi
                else
                    # Accounting can lag a just-submitted parent.
                    history=$(squeue -h -u "$(id -un)" -j "$parent_id" -o '%i|%j|%T' 2>/dev/null || true)
                    if [[ -z $history ]]; then
                        history=$(sacct -X -u "$(id -un)" -j "$parent_id" -nP --format=JobIDRaw,JobName%64,State)
                    fi
                    case $history in
                        "${prefix}RUNNING"|"${prefix}PENDING"|"${prefix}CONFIGURING"|"${prefix}COMPLETING")
                            [[ $kind != confirm ]]
                            dependency=(--dependency="afterok:$parent_id" --kill-on-invalid-dep=yes)
                            ;;
                        *) echo 'Expected a live or committed shared-teacher job' >&2; exit 2 ;;
                    esac
                fi
            else
                usage >&2; exit 2
            fi
            if [[ -n $(squeue -h -u "$(id -un)" -n "casl-$task" -o '%i') ]]; then
                printf 'The same task is already queued: %s\n' "$task" >&2
                exit 2
            fi
        fi
        log_dir="$root/jobs/acceptance"
        case $task in
            belief-cache|belief-evolution|belief-motion|belief-equation|belief-external|belief-fusion|belief-pairs|belief-origin|belief-spread|belief-law|belief-archive)
                partition=${3:-6240-36C-192G}
                log_dir="$root/jobs/acceleration"
                [[ -z $(squeue -h -u "$(id -un)" -n casl-$task -o '%i') ]] || exit 2
                resources=(--time=06:00:00 --nodes=1 --ntasks-per-node=1 --cpus-per-task=4)
                ;;
            data-prep)
                partition=${3:-6126-24C-192G}
                log_dir="$root/jobs/data-prep"
                resources=(--time=03:00:00 --cpus-per-task=2)
                ;;
            cpu-check)
                partition=${3:-6126-24C-192G}
                resources=(--time=00:20:00 --cpus-per-task=2)
                ;;
            bf-env|flow-env|echolvfm-assets)
                partition=${3:-6126-24C-192G}
                log_dir="$root/jobs/acceleration"
                resources=(--time=00:45:00 --cpus-per-task=2)
                ;;
            gpu-smoke)
                partition=${3:-gpu-L20}
                resources=(--time=00:30:00 --nodes=1 --ntasks-per-node=1
                           --cpus-per-task=3 --gres=gpu:1)
                ;;
            transfer-pretrained|transfer-random|drift-*|casl-flow-handoff|casl-flow-handoff-resume-*|casl-flow-handoff-reuse-*|flow-attribution|flow-attribution-resume-*|flow-student-*)
                [[ ${3:-} == gpu-* ]] || { echo 'Explicit GPU partition required' >&2; exit 2; }
                if [[ $task == drift-* && ! $task =~ ^drift-(control|long|residual|adaptive|combined)-[1-9][0-9]*-[1-9][0-9]*$ ]]; then
                    usage >&2; exit 2
                fi
                if [[ $task == transfer-* && ${#dependency[@]} == 0 ]]; then
                    [[ -s $root/external/echolvfm-linear/ready ]] || { echo 'EchoLVFM assets not yet verified' >&2; exit 2; }
                fi
                partition=$3
                log_dir="$root/jobs/acceleration"
                wall=12:00:00
                cards=1
                if [[ $task == flow-student-belief-rb-rt-* ]]; then wall=03:00:00; fi
                if [[ $task == flow-student-belief-rb-matched-* || $task == flow-student-belief-rb-inc-* || $task == flow-student-belief-rb-swaps || $task == flow-student-belief-rb-std-* || $task == flow-student-belief-rb-blind ]]; then wall=07:00:00; fi
                if [[ $task == flow-student-belief-fusion-* ]]; then wall=03:00:00; fi
                if [[ $task == flow-student-belief-adapt-* || $task == flow-student-belief-decision || $task == flow-student-belief-local-correct ]]; then wall=03:00:00; fi
                if [[ $task == flow-student-belief-fusion-final ]]; then wall=12:00:00; fi
                if [[ $task == flow-student-belief-fusion-expand ]]; then wall=01:30:00; fi
                if [[ $task == flow-student-v2-diagnostic || $task == flow-student-belief-recon-* ]]; then wall=00:20:00; fi
                if [[ $task == flow-student-full-* || $task == flow-student-1024-* || $task =~ ^flow-student-belief-(f1|f2|m7) ]]; then wall=36:00:00; fi
                if [[ $task == flow-student-1024-existing-* ]]; then wall=04:00:00; fi
                if [[ $task == flow-student-full-teacher || $task == flow-student-full-teacher-resume-* ]]; then
                    cards=4
                fi
                resources=(--time="$wall" --nodes=1 --ntasks-per-node=1
                           --cpus-per-task="$(( 3*cards ))" --gres=gpu:"$cards")
                if [[ $task == flow-student-full-* && $task != flow-student-full-teacher* ]] ||
                   [[ $task == flow-student-1024-* && $task != flow-student-1024-teacher* ]] ||
                   [[ $task =~ ^flow-student-belief-(f1|f2|m7|predict|policy|coupled|paired500|evolve|cross|memory|calibrate|extra|response|fusion-(pilot|expand)|fusion-(continue1|real[12]|dist[12])|fusion-engine|fusion-(pilot2|graph)|fusion-(expand2|history)|fusion-final|fusion-long|fusion-projection|fusion-margin|fusion-stress|fusion-ref|hset-(update|score|particles|structured|joint|fixed)) ]]; then
                    resources+=(--requeue --open-mode=append)
                fi
                ;;
            bf-smoke|bf-train|seqdiff-smoke|seqdiff-train|seqdiff-resume-*|accel-compare|\
            bf-core|seqdiff-core|bf-core-resume-*|seqdiff-core-resume-*|accel-core-test|delay-recon|delay-recon-resume-*|flow-compare|flow-compare-resume-*|sequence-belief|sequence-belief-resume-*)
                partition=${3:-gpu-L20}
                if [[ $task == flow-compare* ]]; then partition=${3:-gpu-A6000}; fi
                log_dir="$root/jobs/acceleration"
                wall=00:20:00
                if [[ $task == *-train || $task == *-core || $task == *-resume-* ]]; then wall=12:00:00; fi
                if [[ $task == accel-compare ]]; then wall=03:00:00; fi
                if [[ $task == accel-core-test ]]; then wall=10:00:00; fi
                if [[ $task == delay-recon* ]]; then wall=12:00:00; fi
                if [[ $task == flow-compare* ]]; then wall=12:00:00; fi
                if [[ $task == sequence-belief* ]]; then wall=12:00:00; fi
                resources=(--time="$wall" --nodes=1 --ntasks-per-node=1
                           --cpus-per-task=3 --gres=gpu:1)
                ;;
            *) usage >&2; exit 2 ;;
        esac

        # The interactive `sbatch` alias is unavailable in this Bash script.
        # Use the school's wrapper directly so its resource policies still apply.
        submitter=$(command -v sbatch_wrapper || true)
        if [[ -z $submitter ]]; then
            submitter=/usr/bin/sbatch_wrapper
        fi
        if [[ ! -x $submitter ]]; then
            printf 'School submitter not found: %s\n' "$submitter" >&2
            exit 1
        fi
        # Some GPU compute nodes have no Git. Record checkout revisions at submission.
        job_args=("$(git -C "$repo" rev-parse --verify HEAD)")
        if [[ $task == casl-flow-handoff-reuse-* ]]; then
            [[ $task =~ ^casl-flow-handoff-reuse-([1-9][0-9]*)$ ]] || { usage >&2; exit 2; }
            parent=${BASH_REMATCH[1]}
            folder="$log_dir/casl-flow-handoff-$parent"
            history=$(sacct -X -u "$(id -un)" -j "$parent" -nP --format=JobIDRaw,JobName%64,State)
            case $history in
                "$parent|casl-casl-flow-handoff|FAILED"|"$parent|casl-casl-flow-handoff|TIMEOUT") ;;
                *) echo 'Expected an interrupted handoff job owned by this account' >&2; exit 2 ;;
            esac
            [[ -s $folder/manifest.json && -s $folder/handoff.json && -s $folder/handoff.pt && -d $folder/cold ]]
        fi
        if [[ $task == *-resume-* ]]; then
            if [[ ! $task =~ ^(seqdiff|seqdiff-core|bf-core|delay-recon|flow-compare|sequence-belief|casl-flow-handoff|flow-attribution|flow-student-[a-z0-9-]+)-resume-([1-9][0-9]*)$ ]]; then
                usage >&2; exit 2
            fi
            original=${BASH_REMATCH[1]}
            prior=${BASH_REMATCH[2]}
            if [[ $original == seqdiff ]]; then original=seqdiff-train; fi
            folder="$log_dir/$original-$prior"
            if [[ -e $folder/paired_results.tar.gz ]]; then
                printf 'ViViT job %s already exported its results\n' "$prior" >&2
                exit 2
            fi
            state=vivit/training_state.json
            if [[ $original == bf-core ]]; then state=belief/codec/last.pt; fi
            if [[ $original == delay-recon || $original == flow-compare ]]; then state=manifest.json; fi
            if [[ $original == sequence-belief ]]; then state=manifest.json; fi
            if [[ $original == casl-flow-handoff ]]; then
                state=manifest.json
                [[ ! -e $folder/complete.json ]] || { echo 'Hybrid job is already complete' >&2; exit 2; }
            fi
            if [[ $original == flow-attribution ]]; then
                state=lock.json
                [[ ! -e $folder/complete.json ]] || { echo 'Attribution job is already complete' >&2; exit 2; }
            fi
            if [[ $original == flow-student-* ]]; then
                if [[ -n $(squeue -h -u "$(id -un)" -j "$prior" -o '%i' 2>/dev/null || true) ]]; then
                    printf 'Student job %s is already under the scheduler\n' "$prior" >&2
                    exit 2
                fi
                case $original in
                    flow-student-teacher|flow-student-v2-teacher|flow-student-full-teacher|flow-student-1024-teacher) state=manifest.json ;;
                    flow-student-1024-existing-*) state=existing_run.json ;;
                    flow-student-confirm-*|flow-student-v2-confirm-*) state=shortlisted.tsv ;;
                    *) state=model_run.json ;;
                esac
                [[ ! -e $folder/complete.json ]] || { echo 'Student job is already complete' >&2; exit 2; }
            fi
            [[ -s $folder/revision.txt && -s $folder/$state ]] || {
                printf 'No committed state for %s\n' "$prior" >&2
                exit 2
            }
            read -r revision < "$folder/revision.txt"
            [[ $revision =~ ^[a-f0-9]{40}$ ]] || exit 2
            job_args[0]=$revision
        fi
        if [[ $task == accel-core-test ]]; then
            if ! compgen -G "$log_dir/seqdiff-core-*/vivit/complete.json" >/dev/null; then
                echo "Shared test needs successful seqdiff-core training first" >&2
                exit 2
            fi
            if (( ${#dependency[@]} == 0 )) &&
                ! compgen -G "$log_dir/bf-core-*/belief/complete.json" >/dev/null; then
                echo "Shared test needs successful bf-core training or an active bf-core dependency" >&2
                exit 2
            fi
        fi
        if [[ $task == gpu-smoke || ( $task == bf-* && $task != bf-env ) || $task == seqdiff-* || $task == accel-* || $task == delay-recon* || $task == flow-compare* || $task == sequence-belief* || $task == transfer-* || $task == drift-* || $task == casl-flow-handoff* || $task == flow-attribution* || $task == flow-student-* ]]; then
            # Version lookup reads shared files only. Reject an unusable runtime before queuing.
            if command -v module >/dev/null; then module load cuda-12.8; fi
            env_dir=${CASL_SEU_ENV:-$root/envs/casl}
            cudnn_dir=$("$env_dir/bin/python" "$repo/scripts/seu_casl_cudnn.py" "$root")
            cuda_dir=${CASL_SEU_CUDA_ROOT:-/seu_share/apps/cuda-12.8}
            for program in nvcc ptxas nvlink; do
                [[ -x $cuda_dir/bin/$program ]] || { echo "Missing CUDA program: $cuda_dir/bin/$program" >&2; exit 1; }
            done
            if [[ ! -r $cuda_dir/nvvm/libdevice/libdevice.10.bc || ! -r $cuda_dir/lib64/libcudart.so.12 ]]; then
                echo "Incomplete CUDA toolkit at $cuda_dir (libdevice.10.bc or libcudart.so.12 missing)" >&2
                exit 1
            fi
            printf 'Verified CUDA toolkit and XLA libdevice in %s\n' "$cuda_dir"
            # The model verifies both pristine upstream checkouts with real Git at runtime.
            shared_git=${CASL_SEU_GIT_BIN:-}
            if [[ -z $shared_git ]]; then
                for candidate in "$env_dir/bin/git" /seu_share/apps/git*/bin/git /seu_share/apps/anaconda3-2024.10-1/bin/git; do
                    if [[ -x $candidate ]]; then shared_git=$candidate; break; fi
                done
            fi
            if [[ -z $shared_git ]]; then
                login_git=$(type -P git)
                digest=$(sha256sum -- "$login_git")
                git_dir="$root/runtime/git/${digest%% *}/bin"
                mkdir -p -- "$git_dir"
                shared_git="$git_dir/git"
                if ! cmp -s -- "$login_git" "$shared_git"; then
                    staging=$(mktemp "$git_dir/.git.XXXXXX")
                    cp -- "$login_git" "$staging" && chmod 755 "$staging" && mv -f -- "$staging" "$shared_git"
                fi
            fi
            "$shared_git" --version
            job_args+=("$cudnn_dir" "$cuda_dir" "$shared_git")
            if [[ $task != gpu-smoke ]]; then
                sinfo -h -p "$partition" -o '%P %a %l %G %t %D'
            fi
        elif [[ $task == cpu-check ]]; then
            for dependency in vendor/casl vendor/casl/zea; do
                job_args+=("$(git -C "$repo/$dependency" rev-parse --verify HEAD)")
            done
        fi
        if [[ $task == belief-cache || $task == belief-evolution || $task == belief-motion || $task == belief-equation || $task == belief-external || $task == belief-fusion || $task == belief-pairs || $task == belief-origin || $task == belief-spread || $task == belief-law || $task == belief-archive ]]; then
            archive="$root/runtime/belief-${job_args[0]}.tar"
            parts=(src)
            if [[ $task == belief-archive ]]; then parts+=(scripts/quickshow configs/student_1024_validation.json configs/student_1024.yaml configs/splits/split.yaml); fi
            git -C "$repo" archive "${job_args[0]}" "${parts[@]}" > "$archive.$$"
            mv -f "$archive.$$" "$archive"
            job_args+=("$(sha256sum "$archive" | cut -d ' ' -f1)")
        fi
        mkdir -p -- "$log_dir"
        printf 'Log directory: %s\n' "$log_dir"
        exec "$submitter" --job-name="casl-$task" --partition="$partition" \
            "${resources[@]}" "${dependency[@]}" --output="$log_dir/%x-%j.log" \
            "$repo/scripts/seu_casl_job.sh" "$task" "$repo" "${job_args[@]}"
        ;;
    status|logs)
        if (( $# != 2 )) || [[ ! $2 =~ ^[0-9]+$ ]]; then usage >&2; exit 2; fi
        job_id=$2
        if [[ $1 == status ]]; then
            if command -v sjob >/dev/null; then
                exec sjob -j "$job_id"
            fi
            exec sacct -j "$job_id" --format=JobID,Partition,State,ExitCode,Elapsed
        fi
        shopt -s nullglob
        logs=("$root/jobs/data-prep"/casl-*-"$job_id".log
              "$root/jobs/acceptance"/casl-*-"$job_id".log
              "$root/jobs/acceleration"/casl-*-"$job_id".log)
        if (( ${#logs[@]} == 1 )); then
            exec tail -n 50 -F -- "${logs[0]}"
        fi
        if command -v speek >/dev/null; then
            exec speek -f "$job_id"
        fi
        printf 'No unique local log for job %s. Check the job status first.\n' "$job_id" >&2
        exit 1
        ;;
    help|-h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
