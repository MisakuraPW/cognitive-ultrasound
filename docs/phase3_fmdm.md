# Phase III · frozen score acquisition and CASL reconstruction

Use scripts/phase3_seu.sh submit STAGE gpu-L20 FULL_COMMIT on the school checkout. The launcher pins an exported Git tree, upstream CASL/Zea and the official checkpoint. Reuse a failed same-version output by appending the original job ID, after checking sacct. Never replace a running job. Paths under ~/casl/jobs/acceleration are casl-phase3-STAGE-ID.log and phase3-STAGE-ID/. All jobs are evaluation only. No official test videos.

## Shared evidence

The quickshow reference is rebuilt from 1977700 and 1978013. Validate the study, benchmark payload, score masks, cold observations, two-particle references and RNG keys. F0 1937654 + score 1977239 remains four particles, Euler 2, 14/112 real lines. The reconstruction warm path follows physical posterior particle zero with its original keys, three slots, FP32, 450 start (449 noise index), DPS every step. Measure against archived double-particle first readouts; timing includes different host work, not a kernel-only speedup. The shared alignment pilot is owned by the other branch (2009050). No re-training or online feedback from late slots.

## readout

96 validation videos, first min(64,N) frames (6,031 warm frames). Evaluate 4/8/16/50, retain full unprojected windows and keys on SHARE. The observation projection always uses the target frame and the original nonzero rule. Available targets start at 1 and end at N-1-wait, common targets end at N-3. Time differences are between consecutive scored frames. Uniform average MSE equals mean component MSE minus prediction variance. The first warm call of each engine includes compile time. Report both wall and synchronized step measures. Archive comparisons use all warm targets.

## innovation

The exact readout parent is 2009130. Use the first 16 cases, 32 warm frames, no adaptive selection. Compare on frames 3,10,17,24,31 under the same reference pre-state. seq retains the past window. prev, neutral and real replace only the depth-pair means of its last slot with the previous FM mean, the FM update with zero coarse innovation (repeat the previous mean at measured columns), and the real update. residual adds only real minus neutral. All keep original depth-pair high frequencies. The neutral intervention does not remove the mask or represent a learned prior. Matched FM noise, no counterfactual writeback to FM. Check exact archived actions. Toggle only the current measurement in DPS, retaining past slots, evaluation projection and true unknown mask. Raw observed errors precede the final projection. Recursive real injection writes its own CASL posterior and is compared with the original seq chain. Only the last comparison allows changed history. Branch timing includes scoring, not online latency.

## blocks

Same 16 cases, 32 warm frames, shared cold. Four chunks of 8 with two physically overlapping slots in adjacent windows. First chunk starts from the official cold state. Internal boundaries start from angle-wise linear interpolation of the preceding three sparse frames. One sweep runs chunks independently (4 or 8 steps). The linked arm runs 4 steps, passes the preceding chunk's final posterior as the next chunk's initial state, then repeats 4 steps with identical physical keys. Synchronous one-hop exchange, not an 8-step integration. First block repeats for fixed width. Compare serial 4 and 8 with scan, batched independent 4/8 and linked 4+4. Serial preheat checks scan against unrolled single-particle output. All must have the full clip before this offline implementation releases a batch (first warm output waits up to 31 additional frames). No future measurement enters earlier predictions. Rotate timed order by case after preheat. Seam = first two frames of each noninitial block. No direct throughput claim from nominal step count.

The anonymous analysis.tar.gz includes SHA256.json for its members. Check complete.json, the terminal marker PHASE3_OK, and Slurm exit code before pooling. Compare cases equally, bootstrap paired cases, keep timing separate across hardware.
