# Local F0 posterior correction

Submit once with `bash scripts/run_seu_casl.sh submit flow-student-belief-local-correct gpu-A6000`.
The two sequential entry points are `cognitive_ultrasound.local_probe ... fm` and
`... back`. For recovery use the same pinned commit and output directory.
Restore the last complete epoch including AdamW, regenerate order and noise from
epoch / batch keys, and verify saved case receipts. No test split.

F0 1937654 and score 1977239 are frozen. After one real observation update,
a two-layer 3 by 5 local CNN reads prior and current centers and population
standard deviations, mask, signed measured innovations relative to both centers,
normalized depth and prior angular second differences. Its final pointwise
layer starts at zero. The output shifts all four particles by at most 0.2 and
scales only centered deviations by exp(0.6 tanh(logit)). No second observation
update. The selector never sees the next frame's measurements before planning.

Use 256 training prefixes up to 24 frames, five epochs of 32 batches of 8,
three-update gradient blocks and equal weight on unseen MAE and empirical CRPS.
The training rollout uses the raw frozen policy. After each epoch match corrected
log-score moments to F0 on the same first 32 training prefixes under identical
F0 masks and process noise. Choose lowest joint corrected autonomous loss on
32 development prefixes of up to 32 frames. Apply the same procedure separately
to each inference mode at the selected checkpoint. The cold readout is unchanged.

Reproduce the parent score masks before reusing 2009273 quality. Compare mean
only, joint writeback, and joint readout with raw F0 history. Also force the
same score masks for each mode. Record raw log-score and particle statistics
before moment matching, independent action latency, late quality and paired
differences on 64 validation prefixes (4024 warm frames). Each new trajectory
uses the same first-particle-only FP32 16-step protocol. It is a distinct
backend until equivalence is established. The stored baseline is never used
to tune or select the correction. This experiment concerns one small model
and its inference ablations, with no claim about clinical performance.
