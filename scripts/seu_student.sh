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

if [[ $task =~ ^flow-student-belief-fusion-(pilot|expand)$ ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.fusion_bench "$out" "$data" "$PWD/checkpoints/official" "${BASH_REMATCH[1]}"
fi

if [[ $task =~ ^flow-student-belief-fusion-(continue1|real[12]|dist[12])$ ]]; then
    arm=${BASH_REMATCH[1]}
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.fusion_train "$out" "$data" "$arm"
    exec "$jax_python" -u -m cognitive_ultrasound.fusion_eval "$out" "$data" "$PWD/checkpoints/official" "$arm"
fi

if [[ $task == flow-student-belief-fusion-engine ]]; then
    bench=(-u -m cognitive_ultrasound.fusion_engine "$out" "$data" "$PWD/checkpoints/official")
    "$jax_python" "${bench[@]}" jax
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${bench[@]}" graph
fi

if [[ $task == flow-student-belief-fusion-graph ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.fusion_engine "$out" "$data" "$PWD/checkpoints/official" repair
fi

if [[ $task =~ ^flow-student-belief-fusion-(pilot|expand)2$ ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.fusion_bench "$out" "$data" "$PWD/checkpoints/official" "${BASH_REMATCH[1]}"
fi

if [[ $task == flow-student-belief-fusion-history ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.fusion_history "$out" "$data"
    exec "$jax_python" -u -m cognitive_ultrasound.fusion_history "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task =~ ^flow-student-belief-rb-x[abmn]$ ]]; then
    confirm=(-u -m cognitive_ultrasound.rb_confirm "$out" "$data" "$PWD/checkpoints/official" "${task##*-}")
    if [[ $task == *-xa ]]; then exec "$jax_python" "${confirm[@]}"; fi
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${confirm[@]}"
fi

if [[ $task == flow-student-belief-rb-long-* ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_long "$out" "${task##*-}"
fi

if [[ $task =~ ^flow-student-belief-rb-mem-(bwmem|bmum|bupmem|bfmem)-(811|2718)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_memory "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi

if [[ $task =~ ^flow-student-belief-rb-back([01])$ ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.rb_back "$out" "$data" "$PWD/checkpoints/official" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-null-(nw|nfm)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_null "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-test-(locked|(b1|b2|b2i|b2d|b2u|bs|bset)-(811|2718))$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_test "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-test-lag([01])$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_lag "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-multi-(w|fm|hist|corr)-(811|2718)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_multi_run "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task == flow-student-belief-rb-choose-base ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_choose "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-choose-labels ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_actions "$out" "$data"
fi
if [[ $task =~ ^flow-student-belief-rb-choose-(geom|belief)-([1-9][0-9]*)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_rank "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task == flow-student-belief-rb-cold-analytic ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_start "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-cold-flow ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_coldflow "$out" "$data"
fi
if [[ $task =~ ^flow-student-belief-rb-extend-(bwmem|bfmem)-(811|2718)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_extend "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task == flow-student-belief-rb-hot ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_hotcheck "$out" "$data"
fi
if [[ $task =~ ^flow-student-belief-rb-feedback-(w|fm|joint|plain)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_feedback_run "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-dual-(carry|predict|w)-(811|2718)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_dual_run "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task =~ ^flow-student-belief-rb-matched-(jumpw|jumpf|scoref|lastw|lastf|localf|spreadf)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_matched "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task =~ ^flow-student-belief-rb-rt-(scoref|localf|jumpw|jumpf|lastw|lastf|spreadf)-([1-9][0-9]*)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_dual_time "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task =~ ^flow-student-belief-rb-inc-([shmvj])-([1-9][0-9]*)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_increment "$out" "$data" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
fi
if [[ $task =~ ^flow-student-belief-rb-(pmem|umem)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_pmem "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task == flow-student-belief-rb-swaps ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_swaps "$out" "$data"
fi
if [[ $task =~ ^flow-student-belief-rb-std-(read811|read2718|multi|extend|dual|refine|classic|classicfix|density|cover|ages|gaps|cold|direct)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_standard "$out" "$data" "${BASH_REMATCH[1]}"
fi
if [[ $task == flow-student-belief-rb-blind ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_blind "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-age ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_age "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-cover ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_cover_run "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-online ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_online_check "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-density ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_density "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-cross ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_cross "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-testbank ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_testbank "$out" "$data"
fi
if [[ $task == flow-student-belief-rb-live ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_live "$out" "$data"
fi

if [[ $task == flow-student-belief-rb-membank ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_fullbank "$out" "$data"
fi

if [[ $task == flow-student-belief-rb-tail ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_tail "$out" "$data"
fi

if [[ $task == flow-student-belief-rb-extra ]]; then
    extra=(-u -m cognitive_ultrasound.rb_expand "$out" "$data" "$PWD/checkpoints/official")
    "$jax_python" "${extra[@]}" cold
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${extra[@]}" fm
fi

if [[ $task =~ ^flow-student-belief-rb-diff-([1-9][0-9]*)$ ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.rb_diffusion "$out" "$data" "$PWD/checkpoints/official" "${BASH_REMATCH[1]}"
fi

if [[ $task =~ ^flow-student-belief-rb-(b1|b2|b2u|bs|bset|bwmem|bfmem|nw|nfm)-([1-9][0-9]*)$ ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.rb_train "$out" "${BASH_REMATCH[2]}" "${BASH_REMATCH[1]}"
fi

if [[ $task == flow-student-belief-rb-cache ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.recon_bank "$out" "$data"
fi

if [[ $task == flow-student-belief-decision ]]; then
    decision_probe=(-u -m cognitive_ultrasound.decision_probe "$out" "$data" "$PWD/checkpoints/official")
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${decision_probe[@]}" fm
    exec "$jax_python" "${decision_probe[@]}" back
fi

if [[ $task == flow-student-belief-local-correct ]]; then
    local_probe=(-u -m cognitive_ultrasound.local_probe "$out" "$data" "$PWD/checkpoints/official")
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${local_probe[@]}" fm
    exec "$jax_python" "${local_probe[@]}" back
fi

if [[ $task =~ ^flow-student-belief-adapt-(f0|f2)$ ]]; then
    pair=(-u -m cognitive_ultrasound.selector_pair "$out" "$data" "$PWD/checkpoints/official" "${BASH_REMATCH[1]}")
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${pair[@]}" fm
    exec "$jax_python" "${pair[@]}" back
fi

if [[ $task == flow-student-belief-recon-check ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.recon_single "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-recon-audit ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.recon_audit "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-fusion-margin ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.fusion_margin "$out" "$data"
fi

if [[ $task == flow-student-belief-fusion-projection ]]; then
    proj=(-u -m cognitive_ultrasound.fusion_projection "$out" "$data" "$PWD/checkpoints/official")
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${proj[@]}" actions
    exec "$jax_python" "${proj[@]}" back
fi

if [[ $task == flow-student-belief-fusion-long ]]; then
    long=(-u -m cognitive_ultrasound.fusion_long "$out" "$data" "$PWD/checkpoints/official")
    "$jax_python" "${long[@]}" cold
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${long[@]}" actions
    exec "$jax_python" "${long[@]}" replay
fi

if [[ $task == flow-student-belief-fusion-final ]]; then
    online=graph
    for stage in pilot rest; do
        final=(-u -m cognitive_ultrasound.fusion_final "$out" "$data" "$PWD/checkpoints/official")
        if ! env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${final[@]}" "$online" "$stage"; then
            [[ $online == graph ]] || exit 1
            echo "Graph path failed in $stage. Restarting with eager in a fresh process."
            echo "$stage" >> "$out/graph-fallback.txt"
            online=act
            env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${final[@]}" act "$stage"
        fi
        "$jax_python" "${final[@]}" back "$stage"
    done
    exit 0
fi

if [[ $task == flow-student-belief-fusion-stress ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.fusion_quick "$out" "$data" "$PWD/checkpoints/official" --steps 16 50 --stress
fi

if [[ $task == flow-student-belief-fusion-ref ]]; then
    fusion=(-u -m cognitive_ultrasound.fusion_eval "$out" "$data" "$PWD/checkpoints/official")
    "$jax_python" "${fusion[@]}" cold
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" "${fusion[@]}" actions
    exec "$jax_python" "${fusion[@]}" back
fi

if [[ $task == flow-student-belief-hset-fixed ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.hset_fixed "$out" "$data"
    exec "$jax_python" -u -m cognitive_ultrasound.hset_fixed "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task =~ ^flow-student-belief-hset-(update|score|particles|structured|joint)$ ]]; then
    arm=${BASH_REMATCH[1]}
    test -s "$jobs/flow-student-belief-memory-1976135/complete.json"
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.hset_train "$out" "$data" "$arm"
    exec "$jax_python" -u -m cognitive_ultrasound.hset_report "$out" "$data" "$arm" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-response ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.belief_response "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-extra ]]; then
    exec "$jax_python" -u -m cognitive_ultrasound.memory_extra "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-calibrate ]]; then
    test -s "$jobs/flow-student-belief-memory-1976135/complete.json"
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.calibrate_fm "$out" "$data"
    exec "$jax_python" -u -m cognitive_ultrasound.calibrate_report "$out" "$data" "$PWD/checkpoints/official"
fi

if [[ $task == flow-student-belief-memory ]]; then
    for phase in pilot rest; do
        "$jax_python" -u -m cognitive_ultrasound.memory_report "$out" "$data" "$phase" cold "$PWD/checkpoints/official"
        env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.memory_fm "$out" "$data" "$phase"
        "$jax_python" -u -m cognitive_ultrasound.memory_report "$out" "$data" "$phase" back "$PWD/checkpoints/official"
    done
    exit 0
fi

if [[ $task == flow-student-belief-cross ]]; then
    for phase in pilot rest; do
        "$jax_python" -u -m cognitive_ultrasound.cross_casl "$out" "$data" "$PWD/checkpoints/official" "$phase" cold
        env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.cross_fm "$out" "$data" "$phase"
        "$jax_python" -u -m cognitive_ultrasound.cross_casl "$out" "$data" "$PWD/checkpoints/official" "$phase" back
        "$jax_python" -u -m cognitive_ultrasound.cross_report "$out" "$data" "$phase"
    done
    exit 0
fi

if [[ $task == flow-student-belief-evolve ]]; then
    for phase in pilot rest; do
        env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.evolve_gpu "$out" "$data" "$phase"
        "$jax_python" -u -m cognitive_ultrasound.evolve_casl "$out" "$data" "$PWD/checkpoints/official" "$phase"
    done
    exec "$jax_python" -u -m cognitive_ultrasound.evolve_report "$out"
fi

if [[ $task == flow-student-belief-policy ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.forecast_policy "$out" "$data"
    exec "$jax_python" -u -m cognitive_ultrasound.forecast_tables "$out" policy
fi

if [[ $task == flow-student-belief-coupled ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.coupled_cache "$out" "$data"
    "$jax_python" -u -m cognitive_ultrasound.coupled_run "$out" "$data" "$PWD/checkpoints/official"
    exec "$jax_python" -u -m cognitive_ultrasound.forecast_tables "$out" coupled
fi

if [[ $task == flow-student-belief-paired500 ]]; then
    for phase in pilot rest; do
        env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.paired500 feature "$out" "$data" "$phase"
        "$jax_python" -u -m cognitive_ultrasound.paired500 evaluate "$out" "$data" "$phase" "$PWD/checkpoints/official"
    done
    exec "$jax_python" -u -m cognitive_ultrasound.paired500_report "$out"
fi

if [[ $task == flow-student-belief-predict ]]; then
    env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.predict_run "$out" "$data"
    exec "$jax_python" -u -m cognitive_ultrasound.predict_report "$out"
fi

if [[ $task =~ ^flow-student-belief-(f1|f2|m7)$ ]]; then
    kind=${BASH_REMATCH[1]}
    teacher="$jobs/flow-student-1024-teacher-1937651"
    adapt=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.belief_adapt)
    for ((epoch=1;epoch<=12;epoch++)); do
        [[ ! -s $out/selected.json ]] || break
        [[ ! -s $out/validation/$epoch.json ]] || continue
        "${adapt[@]}" train "$kind" "$out" "$data" "$epoch" 0
        begin=$SECONDS
        "${casl[@]}" validate-full "${common[@]}" --teacher "$teacher" --output "$out" --round "$epoch"
        "${adapt[@]}" decide "$kind" "$out" "$data" "$epoch" "$((SECONDS-begin))"
    done
    test -s "$out/selected.json"
    "${adapt[@]}" test "$kind" "$out" "$data" 0 0
    "${casl[@]}" test "${common[@]}" --teacher "$teacher" --output "$out"
    exec "${adapt[@]}" report "$kind" "$out" "$data" 0 0
fi

if [[ $task == flow-student-belief-probe ]]; then
    probe=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.belief_probe)
    "${probe[@]}" measure "$out" "$data"
    "$jax_python" -u -m cognitive_ultrasound.belief_lock "$out" "$data" "$PWD/checkpoints/official"
    exec "${probe[@]}" summarize "$out" "$data"
fi

if [[ $task == flow-student-full-teacher || $task == flow-student-1024-teacher ]]; then
    full=("$jax_python" -u -m cognitive_ultrasound.student_full_teacher)
    IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Expected GPU list assigned by Slurm}"
    if [[ $task == flow-student-1024-teacher ]]; then
        [[ ${#devices[@]} -eq 1 ]]
        cohort_args="$PWD/configs/student_1024.yaml"
    else
        [[ ${#devices[@]} -eq 4 ]]
        cohort_args="$PWD/configs/student_full.yaml"
    fi
    "${full[@]}" prepare "${common[@]}" --output "$out" --count "${#devices[@]}" --config "$cohort_args"
    mkdir -p -- "$out/shards"
    pids=()
    for rank in "${!devices[@]}"; do
        CUDA_VISIBLE_DEVICES="${devices[$rank]}" "${full[@]}" work "${common[@]}" \
            --output "$out" --rank "$rank" > "$out/shards/$rank-$SLURM_JOB_ID.log" 2>&1 &
        pids+=("$!")
    done
    printf 'FULL_TEACHER_WORKERS %s\n' "$out/shards"
    code=0
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    (( code==0 )) || { echo 'Inspect individual teacher shard logs' >&2; exit 1; }
    exec "${full[@]}" finish --output "$out"
fi

if [[ $task =~ ^flow-student-1024-existing-([1-9][0-9]*)$ ]]; then
    teacher="$jobs/flow-student-1024-teacher-${BASH_REMATCH[1]}"
    "$jax_python" -u -m cognitive_ultrasound.student_full_val "${common[@]}" --teacher "$teacher" --candidate existing
    existing=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_1024_existing)
    for candidate in a-small a-large b-small b-large c-small c-large; do
        "${existing[@]}" acquire --data "$data" --jobs "$jobs" --teacher "$teacher" --output "$out" --candidate "$candidate"
        "${casl[@]}" existing-validate "${common[@]}" --teacher "$teacher" --output "$out/$candidate"
    done
    exec "${existing[@]}" report --data "$data" --jobs "$jobs" --teacher "$teacher" --output "$out"
fi

if [[ $task == flow-student-v2-teacher ]]; then
    exec "${casl[@]}" teacher "${common[@]}" --output "$out" --config "$PWD/configs/student_clips_512.json"
fi

if [[ $task == flow-student-v2-diagnostic ]]; then
    exec env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_diagnostic \
        --teacher "$jobs/flow-student-teacher-1930342" --output "$out/diagnostic.json"
fi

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

if [[ $task =~ ^flow-student-(v2|full|1024)-([abc]-(small|large))-([1-9][0-9]*)$ ]]; then
    protocol=${BASH_REMATCH[1]}
    candidate=${BASH_REMATCH[2]}
    teacher_id=${BASH_REMATCH[4]}
    teacher="$jobs/flow-student-$protocol-teacher-$teacher_id"
    args=(--candidate "$candidate" --teacher "$teacher" --output "$out")
    clips=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_clips)
    compare_full() (
        flock -x 9
        "$jax_python" -u -m cognitive_ultrasound.student_full_compare "$teacher" "$teacher_id" "$jobs"
    ) 9>"$teacher/compare.lock"
    if [[ $protocol != v2 ]]; then
        if [[ -s $out/complete.json ]]; then
            compare_full
            exit
        fi
        "$jax_python" -u -m cognitive_ultrasound.student_full_val "${common[@]}" --teacher "$teacher" --candidate "$candidate"
    fi
    limit=$("$jax_python" - "$teacher" <<'PY'
from pathlib import Path
import sys
from cognitive_ultrasound.student_protocol import CLIP_PROTOCOL, LARGE_PROTOCOLS, verified_teacher
contract = verified_teacher(Path(sys.argv[1]))
assert contract["protocol"] in (CLIP_PROTOCOL,*LARGE_PROTOCOLS)
cfg = contract["clip_config"]
if contract["protocol"] in LARGE_PROTOCOLS:
    from cognitive_ultrasound.student_full_val import schedule
    cfg = schedule(contract)
print(cfg["max_updates"] // cfg["validation_interval"])
PY
)
    for ((round=1;round<=limit;round++)); do
        [[ ! -s $out/selected.json ]] || break
        [[ ! -s $out/validation/$round.json ]] || continue
        "${clips[@]}" train --data "$data" --round "$round" "${args[@]}"
        eval_start=$SECONDS
        if [[ $protocol != v2 ]]; then
            "${student[@]}" validate-full --data "$data" --round "$round" "${args[@]}"
            eval_start=$SECONDS
            "${casl[@]}" validate-full "${common[@]}" --teacher "$teacher" --output "$out" --round "$round"
        else
            "${casl[@]}" validate "${common[@]}" --teacher "$teacher" --output "$out" --round "$round"
        fi
        "${clips[@]}" decide --data "$data" --round "$round" --validation-seconds "$(( SECONDS-eval_start ))" "${args[@]}"
    done
    test -s "$out/selected.json"
    if [[ $protocol == v2 ]]; then
        "${student[@]}" develop --data "$data" "${args[@]}"
        "${casl[@]}" develop "${common[@]}" --teacher "$teacher" --output "$out"
        export CASL_STUDENT_STAGE_SECONDS=$(( SECONDS-start ))
        exec "${report[@]}" develop "${args[@]}"
    fi
    compare_full
    full=("$jax_python" -u -m cognitive_ultrasound.student_full_teacher)
    offline=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "$torch_python" -u -m cognitive_ultrasound.student_full_eval)
    read -r independent_case independent_seed < <("$jax_python" - "$teacher" <<'PY'
from pathlib import Path
import sys
from cognitive_ultrasound.student_full_val import validation_contract
from cognitive_ultrasound.student_protocol import verified_teacher
root=Path(sys.argv[1])
c=validation_contract(root,verified_teacher(root))
print(c["cases"][0],c["seed"])
PY
)
    if [[ ! -s $out/independent.json ]]; then
        "${full[@]}" independent-cold "${common[@]}" --output "$out/independent-cold.npz" --case "$independent_case" --seed "$independent_seed" --fold validation
        "${offline[@]}" --candidate "$candidate" --data "$data" --cold "$out/independent-cold.npz" \
            --weight "$out/selected.pt" --output "$out/independent-acquired.npz"
        "${full[@]}" independent-replay "${common[@]}" --output "$out"
    fi
    "${student[@]}" test --data "$data" "${args[@]}"
    "${casl[@]}" test "${common[@]}" --teacher "$teacher" --output "$out"
    export CASL_STUDENT_STAGE_SECONDS=$(( SECONDS-start ))
    "${report[@]}" test "${args[@]}"
    compare_full
    exit
fi

[[ $task =~ ^(flow-student(-v2)?)-confirm-([1-9][0-9]*)$ ]]
teacher="$jobs/${BASH_REMATCH[1]}-teacher-${BASH_REMATCH[3]}"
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
