# EchoNet TD → Technion transfer

Twelve independent runs cross 18 and 35 real beams out of 140 with six transfer recipes.
All start from the validation-locked EchoNet fresh_TD checkpoint (job 2088389, epoch 22).
The source is a teacher-free model. No CASL weight, teacher trajectory or test criterion enters fitting.
Load the original 112×112 Engine strictly, require the recorded SHA-256, then copy every
one of its 93 named parameter tensors (385,915 entries). Rebuild depth, coordinate and
first-mask buffers on the target grid.

|Arm|Belief grid|Native 652×140 reader|Extra adaptation|
|---|---|---|---|
|A|652×140|Original predictive Dual|None|
|B|112×112|Original predictive Dual|None|
|C|112×140|Original predictive Dual|None|
|D|112×140|Gated interpolation residual|None|
|E|112×140|Gated interpolation residual|CAMUS A4C, reader only|
|F|112×140|Original predictive Dual|CAMUS A4C, reader only|

## Observation contract

Reuse the verified T30 official DAS cache (25 clips, 777 frames, six subjects). The
reference is the native 60 dB log envelope, calibrated at the first exposure with the
same fixed 18 measured beams as T30. No angle is synthesized before selection.
All variants choose the K highest learned scores among 140 physical actions before
revealing any part of that frame. Keep the EchoNet exchange-trained policy without the
extra T30 IQ, encoder or set modules. Flow has four particles, four cold and two warm steps.
The actual readout sees the full selected native columns and enforces both current
and delayed measured values exactly. Its hidden state never informs selection.
T30 random control and matched-mask linear interpolation are retained for evaluation.

For C–F only, apply depth area pooling after masking. B also maps a 112-column
forecast to physical rays with a linear interpolation operator A. Project the measured
residual back through its transpose and divide by max(1, Aᵀm) per column.
Partial support is a soft feature. Only exact angular coincidences are projected in
the virtual posterior. The score head uses particles lifted to 140 columns alongside
physical last reads and ages. Full frames are allowed solely for supervision and metrics.
The 112×112 grid is a normalized field of view, not an angle-by-angle device calibration.

D/E blend the signed native estimate with same-mask linear interpolation, using a
learned gate and a residual conditioned on the private hidden state, interpolation,
prior forecast, belief mean/spread and gap. New final weights start at zero, so the
first blend weights the inherited estimate by sigmoid(-1). The past forecast is not
added a second time. The delayed head revisits the previous displayed image.

## Fitting and evaluation

E/F only use all 500 exported CAMUS A4C sequences (9,964 frames) as auxiliary
training. Infer a centered symmetric sector from square-pixel image extents, restrict
to the supported half angle up to 37.5°, inverse-sample on the reader grid, and use
four fixed passes, freezing both flow and policy. Approximate polar B-mode, not RF.
One adapted reader per recipe and budget is reused for the six independent folds.
No CAMUS benchmark, test-driven choice, independent transfer of CAMUS acquisition,
or simulated future observation.

Each Technion fold trains four subjects, validates on the next cyclic subject and tests
the remaining subject. Reset the full initialization at every fold. Train 48 complete
passes. Freeze acquisition for the first four, then jointly fine-tune with the TD
loss and one exchange time per eligible sequence/block. AdamW with 8-frame truncation,
batch 4, seed 811. Base rates in train.py use smaller steps for inherited acquisition.
Validate both output deadlines at every epoch. Maximize their mean validation PSNR,
lock the weight hash, then replay whole held-out clips with no label input. Lag uses
one new exposure, with the first and last frames falling back to the immediate estimate.
Aggregate clips inside each subject then give all six subjects equal weight. The 12
runs are paired across subjects. Speed is not a selection target; mixed devices preclude
cross-arm speed claims. No training-from-scratch or regular-pattern arm is included.

Use tech32/seu.sh in the isolated NVMe checkout. The check job verifies the input
cache and real checkpoint and checks for leakage on synthetic data. The camus CPU job
converts the auxiliary clips. A–D require only check; E/F also require camus. The report
depends on all twelve trained arms. Logs, snapshots, per-fold hashes, curves, masks,
per-subject quality, summary.csv and paired.csv remain under the NVMe tech32 directory.
Local checks: PYTHONPATH=src:. python -B -m unittest tech32.test_transfer
