#!/usr/bin/env bash
set -euo pipefail

task=$1
root=$2
data=$3
jax_python=$4
# The first rollout's already submitted job wrote its full revision to this log.
# Later jobs pass the revision directly. Pin the code before loading any modules.
revision=${5:-}
if [[ -z $revision ]]; then
    revision=$(sed -n 's/^submitted_repo_rev=//p' "$root/jobs/acceleration/casl-$task-$SLURM_JOB_ID.log")
fi
[[ $revision =~ ^[a-f0-9]{40}$ ]] || { echo 'Missing full submission revision' >&2; exit 2; }
checkout="$root/runtime/acceleration-revisions/$revision"
if [[ $task == flow-student-* ]]; then checkout="$root/runtime/acceleration-revisions/student-$revision"; fi
if [[ $(pwd -P) != "$checkout" ]]; then
    repo=$(pwd -P)
    mkdir -p -- "${checkout%/*}"
    (
        flock -x 9
        if [[ ! -d $checkout ]]; then
            git worktree add --detach "$checkout" "$revision"
        fi
        [[ $(git -C "$checkout" rev-parse --verify HEAD) == "$revision" ]]
        vendor="$repo/vendor/casl"
        if [[ $task == flow-student-* ]]; then
            vendor=$(bash "$checkout/scripts/seu_student.sh" vendor "$root" "$repo")
        fi
        if [[ ! -L $checkout/vendor/casl ]]; then
            if [[ -d $checkout/vendor/casl ]]; then rmdir "$checkout/vendor/casl"; fi
            ln -s "$vendor" "$checkout/vendor/casl"
        fi
        if [[ $task == flow-student-* ]]; then [[ $(readlink "$checkout/vendor/casl") == "$vendor" ]]; fi
        if [[ ! -L $checkout/checkpoints/official ]]; then
            ln -s "$repo/checkpoints/official" "$checkout/checkpoints/official"
        fi
    ) 9>"$checkout.lock"
    cd -- "$checkout"
    export PYTHONPATH="$checkout/src"
    printf 'pinned_acceleration_rev=%s\n' "$revision"
    exec bash scripts/seu_acceleration.sh "$@"
fi
out="$root/jobs/acceleration/$task-$SLURM_JOB_ID"
if [[ $task == *-resume-* ]]; then
    [[ $task =~ ^(seqdiff|seqdiff-core|bf-core|delay-recon|flow-compare|sequence-belief|casl-flow-handoff|flow-attribution|flow-student-[a-z0-9-]+)-resume-([1-9][0-9]*)$ ]]
    original=${BASH_REMATCH[1]}
    prior=${BASH_REMATCH[2]}
    if [[ $original == seqdiff ]]; then original=seqdiff-train; fi
    out="$root/jobs/acceleration/$original-$prior"
    [[ $(cat "$out/revision.txt") == "$revision" ]]
    if [[ $original == casl-flow-handoff || $original == flow-attribution || $original == flow-student-* ]]; then task=$original; fi
else
    if [[ $task == casl-flow-handoff-reuse-* ]]; then out="$root/jobs/acceleration/casl-flow-handoff-$SLURM_JOB_ID"; fi
    mkdir -p -- "$out"
fi
exec 8>"$out/.job.lock"
flock -n 8
if [[ $task =~ ^casl-flow-handoff-reuse-([1-9][0-9]*)$ ]]; then
    parent=${BASH_REMATCH[1]}
    prior="$root/jobs/acceleration/casl-flow-handoff-$parent"
    [[ -d $prior/cold && -s $prior/handoff.json && -s $prior/handoff.pt && -s $prior/manifest.json ]]
    # Separate directories keep new writes in this job. Existing immutable files share disk blocks.
    if [[ ! -f $out/reused_from_job.txt ]]; then
        cp -al -- "$prior/cold" "$out/"
        cp -a -- "$prior/manifest.json" "$prior/handoff.json" "$prior/handoff.pt" "$out/"
        printf '%s\n' "$parent" > "$out/reused_from_job.txt"
    fi
    [[ $(cat "$out/reused_from_job.txt") == "$parent" ]]
    task=casl-flow-handoff
fi
benchmark="$out/benchmark"
if [[ $task == *-resume-* && -d $benchmark ]]; then
    # Benchmark identity includes the physical GPU. Keep the old attempt intact.
    benchmark="$out/benchmark-$SLURM_JOB_ID"
fi
printf 'experiment_output=%s\n' "$out"
export MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 JAX_PLATFORMS=cuda
export KERAS_BACKEND=jax

if [[ $task == flow-compare* ]]; then
    flow_env="$root/envs/flow-zea018-jax0102"
    test -s "$flow_env/flow-versions.txt"
    if [[ $task == flow-compare ]]; then printf '%s\n' "$revision" > "$out/revision.txt"; fi
    export PYTHONNOUSERSITE=1
    exec env LD_PRELOAD="${FLOW_CUDNN_PRELOAD:?Missing verified cuDNN paths}" \
        "$flow_env/bin/python" -u -m cognitive_ultrasound.flow_comparison \
        --data "$data" --reference "$root/jobs/acceleration/delay-recon-1885012" \
        --official-config "$PWD/checkpoints/official/config.json" \
        --preset "$root/external/flowmatching-echonetlvh/preset-60c13f3/3ch-224x112" --output "$out"
fi

if [[ $task == delay-recon* ]]; then
    if [[ $task == delay-recon ]]; then printf '%s\n' "$revision" > "$out/revision.txt"; fi
    exec "$jax_python" -u -m cognitive_ultrasound.delayed_casl --data "$data" \
        --checkpoint "$PWD/checkpoints/official" --output "$out"
fi

if [[ $task == flow-student-belief-rb-risk ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    export JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1
    exec env -u LD_LIBRARY_PATH "$root/envs/fast-belief/bin/python" -u -m cognitive_ultrasound.rb_risk "$out" "$data"
fi
torch_python=$jax_python
if [[ $task == bf-* || $task == accel-compare || $task == accel-core-test || $task == sequence-belief* || $task == transfer-* || $task == drift-* || $task == casl-flow-handoff || $task == flow-attribution || ( $task == flow-student-* && $task != *-teacher ) ]]; then
    torch_python=
    for candidate in "${CASL_SEU_TORCH_PYTHON:-}" "$root/envs/fast-belief/bin/python" "$jax_python"; do
        [[ -n $candidate && -x $candidate ]] || continue
        if env -u LD_LIBRARY_PATH "$candidate" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.backends.cudnn.version()); x=torch.ones(16,16,device="cuda"); assert (x@x)[0,0].item()==16'; then
            torch_python=$candidate
            break
        fi
    done
    if [[ -z $torch_python ]]; then
        printf 'No CUDA Torch found. Set CASL_SEU_TORCH_PYTHON to a compatible user environment.\n' >&2
        module avail 2>&1 | awk '/[Tt]orch|[Cc]ontainer|[Aa]pptainer/{print}' || true
        exit 2
    fi
fi

if [[ $task == flow-student-* ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    if [[ $task == flow-student-full-* && $task != flow-student-full-teacher ]] ||
       [[ $task == flow-student-1024-* && $task != flow-student-1024-teacher ]] ||
       [[ $task =~ ^flow-student-belief-(f1|f2|m7|predict|policy|coupled|paired500|evolve|cross|memory|calibrate|extra|response|fusion-(pilot|expand)|fusion-(continue1|real[12]|dist[12])|fusion-engine|fusion-(pilot2|graph)|fusion-(expand2|history)|fusion-final|fusion-long|fusion-projection|fusion-margin|fusion-stress|fusion-ref|hset-(update|score|particles|structured|joint|fixed))$ ]]; then
        exec bash scripts/seu_student_segment.sh "$out" bash scripts/seu_student.sh \
            "$task" "$root" "$data" "$jax_python" "$torch_python" "$out"
    fi
    exec bash scripts/seu_student.sh "$task" "$root" "$data" "$jax_python" "$torch_python" "$out"
fi

if [[ $task == flow-attribution ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    export CASL_ATTRIBUTION_TIMING_ID="$SLURM_JOB_ID"
    assets="$root/external/echolvfm-linear"
    test -s "$assets/ready"
    args=(--data "$data" --jobs "$root/jobs/acceleration" --output "$out")
    official=("$jax_python" -u -m cognitive_ultrasound.flow_attribution_casl)
    torch_run=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "PYTHONPATH=$assets/dependencies:$PYTHONPATH" "$torch_python" -u -m)
    checkpoint=(--checkpoint "$PWD/checkpoints/official")
    "${official[@]}" prepare "${args[@]}" "${checkpoint[@]}"
    "${torch_run[@]}" cognitive_ultrasound.flow_attribution_speed "${args[@]}" --assets "$assets"
    "${torch_run[@]}" cognitive_ultrasound.flow_attribution_torch probe "${args[@]}" --assets "$assets"
    "${official[@]}" branches "${args[@]}" "${checkpoint[@]}"
    "${torch_run[@]}" cognitive_ultrasound.flow_attribution_torch close "${args[@]}" --assets "$assets"
    "${official[@]}" closed "${args[@]}" "${checkpoint[@]}"
    exec "$jax_python" -u -m cognitive_ultrasound.flow_attribution "$out"
fi

if [[ $task == casl-flow-handoff ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    assets="$root/external/echolvfm-linear"
    test -s "$assets/ready"
    shared=(--data "$data" --jobs "$root/jobs/acceleration" --output "$out")
    official=("$jax_python" -u -m cognitive_ultrasound.hybrid_casl)
    flow=(env -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 "PYTHONPATH=$assets/dependencies:$PYTHONPATH"
          "$torch_python" -u -m cognitive_ultrasound.hybrid_bridge)
    checkpoint=(--checkpoint "$PWD/checkpoints/official")
    "${official[@]}" prepare "${shared[@]}" "${checkpoint[@]}"
    "${flow[@]}" fit-pilot "${shared[@]}" --assets "$assets"
    "${official[@]}" verify-pilot "${shared[@]}" "${checkpoint[@]}"
    "${flow[@]}" acquire "${shared[@]}" --assets "$assets"
    exec "${official[@]}" report "${shared[@]}" "${checkpoint[@]}"
fi

if [[ $task == transfer-* || $task == drift-* ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    assets="$root/external/echolvfm-linear"
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$assets/dependencies:$PYTHONPATH"
    exec env -u LD_LIBRARY_PATH "$torch_python" -u -m cognitive_ultrasound.sequence_transfer_run "$task" \
        --assets "$assets" --data "$data" --jobs "$root/jobs/acceleration" --output "$out"
fi

if [[ $task == sequence-belief* ]]; then
    if [[ $task == sequence-belief ]]; then printf '%s\n' "$revision" > "$out/revision.txt"; fi
    exec env -u LD_LIBRARY_PATH "$torch_python" -u -m cognitive_ultrasound.sequence_belief_run \
        --data "$data" --jobs "$root/jobs/acceleration" --output "$out"
fi

if [[ $task != *-resume-* ]]; then
    printf '%s\n' "$revision" > "$out/revision.txt"
    "$jax_python" -u scripts/seu_acceleration.py configure "$task" "$out" "$data" "$jax_python" "$torch_python"
fi
case $task in
    bf-*)
        bf_action=run
        if [[ $task == *-resume-* ]]; then bf_action=resume; fi
        env -u LD_LIBRARY_PATH "$torch_python" -u -m cognitive_ultrasound.fast_belief "$bf_action" --config "$out/training.json" --output "$out/belief"
        ;;
    seqdiff-*) "$jax_python" -u scripts/seu_acceleration.py train-vivit "$out" ;;
    accel-compare|accel-core-test) ;;
esac
if [[ $task == bf-core || $task == seqdiff-core || $task == *-core-resume-* ]]; then
    if [[ $task == bf-* ]]; then stage=belief; else stage=vivit; fi
    test -s "$out/$stage/complete.json"
    printf 'SEU_CORE_TRAIN_OK %s\n' "$out"
    exit 0
fi
"$jax_python" -u -m cognitive_ultrasound.speedbench run --config "$out/benchmark.json" --output "$benchmark"
"$jax_python" -u scripts/seu_acceleration.py summarize "$out" --benchmark "$benchmark"
