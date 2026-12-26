# Measuring the decision value of a new observation

This directory isolates the E7 and E8 probes from the teacher-free TD replay. Only the raw-measurement transfer jobs train an imaging system. The probes do not consume generated particles, teacher data or saved test images.

## Receipts

| Slurm task | Job | Code at submission | Purpose |
| --- | ---: | --- | --- |
| inventory | 2100722 | b6ca414 | Paired Technion channel and target sizes, OCMR XML and readout headers |
| echo | 2100723 | b6ca414 | Full training, validation and test observables using the locked manifest |
| e7, e7wide | 2100845, 2100846 | 68f840d | Single-line and complete-action comparisons |
| e8wide | 2100862 | 33664a5 | Rank refresh, complete mask |
| e8r | 2100888 | 59e8bb4 | Rank refresh after conditioning the unknown public summary on the lagged reading |
| evidence | 2101061 | 2257a69 | Outcome by switch direction, scalar features and preference calibration |
| teaser | 2101724 | b40aed9 | Matched validation moments and paired replay with a fixed linear interpolator |
| rfpack, mrpack | 2100923, 2100924 | 854e13c | Measurement-domain inputs, targets, file-level MRI allocation |
| mrtrain, rftrain-abcdef | 2101020, 2101021 | 57e37e9 | Per-model fitting, validation lock, frozen test and random-action replay |
| mraudit, rfaudit | 2103354, 2103418 | 5857f3c | Check test allocation, per-frame masks, validation lock and timing receipts |

The two training jobs were pending in gpuB and were reassigned to miggpuB under their existing job IDs. Both executed on NVIDIA H100 80GB HBM3 MIG 3g.40gb instances. All figures use observed runtime hardware from the weight receipts.

The original narrow E8 job 2100861 stopped on a nearly empty training stratum (one observation). Its partial results are excluded. With the relative anchor feature in e8r, all cells have at least 705 events and the predeclared merge fallback never runs. No outcome-dependent masking, teacher distillation or regular rotating line template is used.

The launch guard in seu.sh rejects duplicate tasks. Each output directory under ~/casl/jobs/meas27 records the snapshot and Slurm allocation. The two imaging evaluations have separate protocols, model checkpoints, training curves and decision receipts in each fold. An audit runs after the corresponding training allocation and only reads locked results. A user changing site or dataset paths should also change the launch configuration and select a new result root.

## Locked probes

Events use t−2, t−1 and t as a sparse history, with a decision before t+1. The columns that are scored in the central analysis remain hidden under both actions. For e7 the masks have 13 common positions plus one candidate. For e7wide the complete masks of size 14 are disjoint. Each layer is fitted per geometry, depth band and time horizon. The timeline is restarted from the same history for each event and does not represent a complete free rollout. The two action readouts share a model class and use separate fits. They are frozen across all decision rules and the E8 replay. A five-frame window is never formed across a video boundary.

A two-way video split of train uses one half for the readouts and the other for the decision models, then reverses roles. Training weights give each video equal mass. E8 estimates rank tables from the whole train split, with fractional bin-boundary mass and two fixed seeds for ties. In each history class, both branches share post-measurement conditional marginal quantiles. The coupling varies. At decision time, possible public readouts are integrated out. All calibration thresholds use training support only. Event-weighted E8 tables and video-weighted evaluation estimate distinct quantities. Decisions are always scored on separate videos. Test has been used in earlier exploratory analyses.

Uncertainty intervals sample whole videos with replacement after averaging within each video across time, folds, depth and geometry. Relative improvement equals the paired difference of means divided by the reference mean. Values can be negative. No multiplicity adjustment or patient-identity claim is made.

## Opening figure

The pixel replay in teaser.py is a distinct companion to the E7 contrast experiment. It fixes one geometry (37, 74) and 24 depth bins (40 through 63). The two policies fit a regularized regression of the B-minus-A loss on features of the four measured anchors, before and after including the latest echoes. The interpolation ruler and the two candidate masks are frozen. All 96 targets lie on the same four hidden neighboring lines. A visible-score match identifies two opposite switches in a single validation cine. The match only uses predicted margins and a minimum separation of five frames. The training quartile threshold and the two validation times are logged. Validation case selection does not use the loss of either future branch.

Run the meas27.graphics.teaser module on the local verified bundles. The left of the figure shows only the anchor echoes and the fixed plan. The right uses the retrospective next-frame reference and two unselected/selected candidate errors with common scaling. The code verifies the 96 pixel values independently from the reference. Figures use the rendered coordinates -45 to +45 degrees and a fixed intensity range. The selected measurements alone determine the local estimates. The two examples do not represent the full test distribution.

## Transfer scope

The reference is the fresh_TD trunk from field_model.py, including low and detail channels, through-time training, four particles, four cold steps and two later steps. Line choice uses a detached previous field. Training uses a random warm phase, then a paired alternative set with the same history and noise. The candidate reward averages errors at the two display deadlines. A fixed initial exposure starts every sequence. A physical adapter and private image-domain state replace the image-column projection which would be invalid for these measurements. All parameters start fresh.

* [Technion cardiac IQ](https://huggingface.co/datasets/nvidia/Open-H-RF/blob/main/technion/cardiac/README.md) is credited to the Technion data contributors in the Open-H-RF card, CC BY 4.0. A selected action reads a complete transmission. Six features are local to its 64 receive elements. The paired DAS envelope is used only as a target. Fixed log compression and axial resampling produce a 160 × 140 evaluation grid. The budget is 18 of 140. Subject a to f is held out once each. The next letter in cyclic order is for validation.
* [OCMR](https://www.ocmr.info/) uses the [public acquisition reader convention](https://github.com/MRIOSU/OCMR/blob/master/Python/read_ocmr.py) for encoded readout, asymmetric padding and native ky. The implementation reads ISMRMRD acquisitions directly, checks repetition counts per line, averages repeated complex readouts, transforms along kx, crops to reconX and resamples to 128 readout positions. It keeps native ky and all coils. The input scale is 1.5 times the 99.5th percentile of the RSS image of the mandatory ten central lines of the first phase. Reference RSS images are clipped to [0,1] with that scale. The budget is ceil(ky/4), including the ten anchors. The split is stratified by view and scanner at source file level. Multiple slices stay together. Patient independence cannot be asserted. This is retrospective cine replay.

The audit verifies every mask and its padding, mandatory ACS coverage, initial action equality, split disjointness and completeness, validation-selected epoch and frozen weights. The active and random test arms share one trained reader in each fold. Random actions retain the cold mask, budget and MRI ACS. The raw term in the output refers to the same-mask coherent-envelope interpolation or multicoil zero-filled RSS. The evaluation reports the mean of frame PSNR values in a sequence, followed by sequence averaging within each test subject or source file, then equal group weights. It excludes acquisition hardware, input packing, file I/O and reference scoring from GPU timing. Waiting one more measurement is a distinct latency. No EchoNet versus raw-domain PSNR or timing ratios are implied.

## Reproduction

Run with PYTHONPATH containing src and the repository root. Python tests use unittest discovery under meas27. The training environment uses PyTorch, numpy, h5py and PyYAML, with the matching Blosc HDF5 plugin for the official IQ release. Plotting requires Matplotlib and a Chinese font. With M27_REPORT pointing at the local evidence folder containing data, run the modules meas27.graphics.records, meas27.graphics.figures and meas27.graphics.mechanism in order. Use a browser with print styles and background images enabled to export each self-contained HTML. The included print.cjs uses an isolated Chromium process and checks pagination and overflow.

For Figure 1, also run meas27.graphics.teaser followed by meas27.graphics.onecol before meas27.graphics.mechanism. Both layouts use the same four unseen lines. The optional narrow layout is 3.25 inches wide. The article illustrations use real held-out EchoNet measurements and pixel errors in a retrospective line-sampling simulation.

For the cross-domain report run meas27.graphics.records, meas27.graphics.transfer_tables, meas27.graphics.positions, meas27.graphics.transfer_fig, and meas27.graphics.transfer_pages. The group reducer checks the acquisition index hash, masks, selected epochs, training receipts and every test sequence. The sequence-averaged GPU timings exclude physical waiting, raw input packing and reference computation. Effective processing FPS uses all frames divided by their total timed duration. The wall times include the first model step of each sequence. No end-to-end scanner FPS estimate is intended.

The post hoc position summary re-reads the original packed masks (tracemask.tgz). It excludes the shared initial frame and omits required MRI calibration lines from each free-budget statistic. It reports the share of free choices near the center, the share at the two endpoints, the longest contiguous unmeasured gap and eight-frame coverage. Fixed positions and overlap may explain part of an observed difference between policies. These summaries do not establish a causal role for any one statistic.

Do not redistribute raw clinical scans or credentials in the repository. The local plotting bundle contains aggregated records and compact display panels, with no raw channel arrays or model parameters.
