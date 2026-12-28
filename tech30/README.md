# Technion native DAS acquisition study

The input is the published complex **beamformed** data in Open-H-RF Technion
cardiac track 0. An acquisition here reveals one column of that array.
This is retrospective scanline replay, not a claim that this code can
independently regenerate that column from one raw transmission or that
wall-clock ultrasound scan time is divided by the sampling ratio.

We use all 25 loops (777 frames) at 652 depth samples × 140 native angles.
Loop prefixes a through f define six subject groups, with only one loop for f.
Each fold holds out one group, validates on its cyclic successor and trains
on the other four. Every loop is tested once per arm. The primary average
weights subjects equally after averaging loops within each subject.
This is within-dataset evaluation with a small number of people.

## Design

- Compare 18/140 (prior budget, 7.78×) and 35/140 (4×). Cold measurements
  use nested fixed masks. The common first 18 acquired lines determine one
  display calibration per loop, retained for all time steps. White is 1.25
  times the 99.9th percentile of that exposure's envelope. The target is
  the full DAS envelope on a 60 dB scale in [0,1]. No angular or depth
  resizing, gain from the full frame, temporal normalization or scan conversion.
  These values are not comparable to the old 160-row compressed target.
- Cross the measurement representation and action head within each budget.
  Both receive measured log-envelope A. The equal-sized extra encoders take
  either (A,A²) or (A cos θ,A sin θ), where θ is the IQ phase. This is a
  test of phase-bearing inputs, not a raw channel beamformer. The score head
  takes the best K scores. The set head adds learned pair terms and greedily
  updates marginal scores without looking at any part of the current frame.
- Fresh TD flow with four particles, four cold and two warm solver calls.
  Predictive dual memory returns the immediate frame and a one-frame delayed
  refinement, with immediate fallback on the two endpoints. Both enforce
  acquired samples exactly. No readout enters the action head. No teacher,
  CASL weights, EchoNet weights or prior Technion checkpoints.
- All arms use the existing 48-epoch procedure, seed 811, four loops per
  batch, eight-frame gradient truncation, six exploration epochs, and full
  validation each epoch. Model selection maximizes mean immediate and lagged
  validation PSNR after exploration. The frozen test compares the active
  policy with random and rotating uniformly spaced angles at identical K.
  Those test controls share the frozen model and cold frame. Rotating masks
  do not enter learning or validation. A linear interpolator uses each
  exact mask. None of the controls is a separately optimized reconstructor.
- Score PSNR, SSIM, MAE, unmeasured MAE, NRMSE and amplitude consistency.
  Time the GPU-resident batch-one acquisition and reader, including mask
  selection and noise, excluding IQ loading, beamforming, display conversion,
  interpolation, metric computation and hardware scan time. Cold and warm ms
  are CUDA event measurements. Whole FPS uses summed frames and the sum of
  synchronized replay times. Lag adds one observation interval beyond compute.
  Only compare speed within the same GPU configuration.

## Execution and records

The reserved directory is /seu_nvme/home/chenchuan/$USER/casl/jobs/tech30.
The school's ordinary storage supplies only the read-only HDF5 and environment.
The pack job checks source SHA256 and exact agreement with the existing
sector29/tech/<loop>/native.npz complex cache. Keep that cache until training
has ended. Each GPU holds the pointwise transforms in device memory.

Run tech30/seu.sh submit with a task name, full published revision, partition,
and dependency IDs. Submit pack first. Each of 18/35 × env/iq × score/set
has its own GPU job (e.g. 18-iq-set) depending on pack. The report job
depends on all eight. The wrapper refuses existing receipts or task folders.
Each model contains a to f folders with splits, full histories, weights,
locked hashes, selections, timings, comparisons and compact held-out samples.
See report/summary.csv for the active arm metrics and report/paired.csv for
the six subject-level signed differences. They are descriptive effects at
one training seed, not eight independent patient cohorts.
