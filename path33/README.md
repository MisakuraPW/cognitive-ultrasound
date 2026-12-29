# P33 — Does changing the numerical path change the value of the next read?

This protocol fixes existing checkpoints before any replay. The target model is
2088389 (fresh_TD, K=4); SHA-256 locks are in echo.py. Measured lines are
copied for the current echo state only. The independent Gaussian residual in
fresh_TD is conditioned through a learned centre and a history encoder. Only
the direct source experiment starts its warm integration at individual old draws.

## Experiments

* analytic.py — conditional Gaussian controls. Two equal-cost blocks, a known
  posterior-mean readout and explicit couplings. A toy 4-D counterexample and
  4,096 random covariance instances (8 finite-ensemble replications). This is
  simulation. It is not evidence about the real prevalence of ranking flips.
* echo — a common, closed parent on all EchoNet clips, student only.
  For every t with a previous and subsequent frame, obtain an independent
  warm ensemble from the same visible history. A separate parent seed
  supplies a common eligible pair (boundary 14 vs 15 with 13 shared lines;
  block 12,15,18 vs 13,14,17 with 11 shared). Randomly relabel A/B.
  Compute only scores before opening the next read. Keep private memory and
  canonical parent fixed even if a different solver would pick another set.
  Evaluate the two actions with identical fresh randomness and canonical reader.
  MSE units are in [-1,1]; gain = MSE(B)-MSE(A). The primary outcome is
  equally weighted immediate t+1 and revised t, as in the locked training.
  Separately assess common missing columns, also excluding measured t for
  revised t. This is an intervention at a frozen prefix, not a policy value
  over unrestricted rollouts. Ties get half value; report tie frequencies.
* Dynamics — same vector field, FP32, uniform Euler 1/2/4/8, Heun 2/4/8
  total function evaluations (two calls per interval), late/early denser grids,
  extra K=2/8 at K*NFE=8 and another independent K=4 seed. H16 vs H32 on
  all events. H32 vs H64 on five prespecified validation duration buckets
  (1,8,16,24,30). H32 is a numerical comparator, never a posterior oracle.
  Save per-particle projections in validation only, no actual ultrasound frames.
  In the raw integration coordinates audit variance increments including
  quadratic terms. A separate output comparison holds old state and seeds
  constant while replacing the latest reads by their pre-read forecast.
* Information — remove pair terms, preserve means or marginal scales, change
  particle IDs jointly, per column or between now and prediction. A cyclic
  shift by column preserves depth and time pairing at that column. In addition
  to frozen heads, independently fit linear pair heads on descriptor contrasts
  with standardised ridge 0.003 and no intercept. Recalibration of each solver
  also sees its score margin. Every training video is rolled out fully, t=1
  then every eighth interior event is used for the probe only. Freeze before
  val/test. The 500 val and 500 test videos use *every* interior warm step.
  The probe is a pair predictor, not a replacement for the complete selector.
* roll — full independent closed-loop histories for each solver on 500 val
  and 500 test videos with identical source draws, native cold E4, the same
  trained parameters and one-step lag convention. Separately compare prior
  seed-811 fresh/direct/carry models (lower-dimensional original family)
  on the common TD acquisition stream and identical TD counterfactual
  branches. Each keeps its own recurrent state. No claim that the training
  checkpoint comparison isolates coupling alone.
* Summary is video-macro. Paired resampling uses 3,000 draws of whole videos
  for descriptive 95% intervals. Exploratory reuse of a previously seen test
  split. The oracle gap is not available at inference. K*NFE is a compute
  proxy; probe_timing.csv measures warm decision passes only, batch 1, no
  RNG, no reader, no IO. Latencies are not clinical stack timings.

Local tests: set PYTHONPATH to src and the checkout root, run
python -m unittest path33.test_path. On the cluster each submission snapshots
its committed source; outputs remain on the high-speed filesystem.
