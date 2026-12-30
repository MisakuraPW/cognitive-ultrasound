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


## E4 — prospective decisions on retrospective OCMR, native phase geometry

- The two optional post-lock jobs depend on successful parent training. Use strict
  commit, weight, epoch and cohort checks. No training. Run on **all** 28/49
  validation sources/slices and 27/47 test sources/slices. Source-level paired
  intervals, retaining all phases and receiver channels. Both parents pay for
  the same initial calibration, so 16x has no subsequent choice. Evaluate
  nominal 8x at sweep 1 and nominal 4x at sweeps 1, 2 and 3. Report effective R.
- Change the solver only for the plan at a particular prefix. Project the complex
  particle mean through the paid sensitivity estimate and the ky Fourier
  transform. Never infer complex data from magnitude. Keep all phases sealed
  until each candidate plan is final. No same-phase resampling of previously
  measured lines. Planner interactions are recomputed for the whole group.
- Every competing plan is replayed with a **common native** old belief, then
  its own measurement returns, normal future choices and the frozen whole-cine
  reader. Deduplicate identical plans at the same prefix. The scored target is
  terminal full-cycle RSS, with separate errors on Fourier positions missed by
  both completed branches. Do not infer measurement value from energy alone.
- Uniform Euler 1/2/4/8 and Heun 2/4/8/16/32 calls. 'global' relabels whole
  cine trajectories together. 'local' cyclically permutes identities per
  phase and 'mean' collapses the set **only when planning**. Native cold E4,
  warm E2. A ranking change at a controlled prefix and long-term changes in
  quality after all choices vary are separate quantities. This is a simulation,
  not a claim about delivered scanner timing or a live diagnostic system.


## Empirical control for E2 and E3 using E7's matched readouts

The CPU job moments works entirely on saved full-fold scalar echo measurements,
with no teacher, image model, or MRI assumptions. It uses the same 3 angle
pairs by 3 depth windows, 13+1 and 14-vs-14 plans and four common hidden
targets as E7. Joint outcome = 8 predictions from candidate A, 8 from B,
8 common target contrasts (t and t+1). Train the two actual readouts on one
video fold and estimate conditional moments on the other, reverse, then
average held-out risks. E8's 9 older histories x 5 innovation bins are fit on
training anchors. Group assignment for the decision never uses the shared
t+1 lines or either prospective branch. The fixed decoder sees all paid
measurements of its own branch during scoring. Every video and eligible
anchor is used; primary loss is equal-weight local dual MSE. Cases split by
video. Available history is deliberately coarsened, not a patient posterior.

For squared risk, E[L_B - L_A] is the sum of squared-mean-error difference,
readout-variance difference and minus twice the difference in covariances
of each readout with the target. Test this identity directly, hold current
marginals fixed and substitute old correlation, remove all correlations,
use only means, and fit direct conditional risk (algebraic positive control).
The joint law here is in potential-readout coordinates. Dependence between
A and B alone does not enter the risk of picking just one branch.

Solve conditional affine velocity regressions analytically. Use independent
and minimum-cost Gaussian couplings, isotropic noise, history centering,
old covariance, and 25% isotropic covariance refresh. A shared isotropic
diagonal ridge cancels in the exact gap. Include direct Gaussian sampling
and direct training-cell resampling at K=4,16,64 (512 Monte Carlo repetitions).
A conditional mean shift integrates exactly here, so centered vs uncentered
is a mathematical check. A paired affine transport at one step and a direct
moment map agree in population by construction. None of these facts implies
one-step sufficiency of the neural image flow. All intervals use video-level
resampling, conditional on the fitted rules and Monte Carlo averages.

## Projection follow-up motivated by 2128891

This is exploratory. Setting target correlation to zero mechanically favors
low-variance outputs. Under conditional squared-error projection the opposite
rule is optimal. Compare high variance of the proposed measurement, high
variance of the potential readout, reversal of the decorrelated rule, learned
conditional risk, and a cell-wise linear update with common ridge 0.001.
Evaluate all rules under the same two readers. The first is the original
fixed readout. The second fits a linear map of all 14 paid values in each
condition instead of using the finer history regressors of the fixed reader.
Neither action sees any of the next measurements, including shared lines,
until commitment. Reproduce the previous two fixed-reader risks and the
analytic reverse-choice risk before exporting. Report paired intervals by
video. This follows inspection of the old splits. It is a probe of a local
task and is not a selection run for the deployed acquisition policy.

## Matched reader follow-up after 2128982

The projection experiment changes both history granularity and the readout.
Separate these effects on the same split. The primary comparison is the global
E7 readout using the 36 raw inputs plus 22 deterministic functions against a
linear readout on the same 36 values fit separately per history cell. Also use
linear global and expanded cell-wise readouts and two controls with only
the 14 next readings (cell-specific coefficients implicitly know the cell).
Fit readers on exactly the same fold, estimate each policy on the opposite
fold using the same 45-way decision context and actual squared loss, then
cross every policy with every reader. No selected hyperparameters, same ridge,
same features known at decision time, same next-read cost and evaluation
targets, both geometry families. Positive penalty means matching helps.
Positive interaction is the sum of both matching advantages, not necessarily
a rank reversal. Prior joint-risk numbers must reproduce. This is still
exploratory, with test data previously inspected. No further neural model
selection is made on these videos.

## Stored trajectory audit (lens, CPU post-processing)

Run after echo completes. This reads the precomputed 33-point H64 paths
for the five validation sentinel batches. Each panel holds fixed two scalar
candidate forecasts (mean over depth, low band, A and B). There is no
per-step coordinate fit. One validation event is selected using distance
to the median ranks of projected source spread, endpoint displacement,
excess arc length and the absolute E2 decision margin. Require twelve
events on each side. Neither outcomes, solver disagreement nor test-set
examples enter the selection. Plot coordinates are translated and divided
by one shared start RMS. The connected path is a set of Heun endpoints
in the model's internal time before clipping. The accompanying strip uses
a fresh candidate pair for each time and aligns their labels to H32.

For all eligible val/test times, form quartiles of absolute H32 score gap
within each video and comparison. Report per-video macro summaries.
Opportunity at a disagreement is the observed absolute cost weighted by
the extent of the choice change, without assuming H32 is the correct
decision. These exploratory statistics do not train a new network, alter
the policy, require raw scans or select a new checkpoint.
