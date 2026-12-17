# Locked angular covariance comparison

Run on the existing 1024 F0, score winner 1977239 and 1937651 teacher. Use the original 500 validation file order from student_1024. Zero-based [104,168) selects weights. [204,364) evaluates, excluding the previous 100 and last 64. These cases have appeared in historical validation analyses. Never use test. Keep up to the first 64 frames, exclude cold in metrics.

The shared ref uses 4 FM particles at 2 Euler evaluations and the old score, F0, fixed template and fixed empirical planners. They share the same 14-line cold and replay all differing actions via FP32 2-particle CASL 500/50 with external keys checked. No FM conditioning of reconstruction.

The three selectors start at identical score outputs. Continue1 adds no parameters. Real and dist add identical zero-output point and conditional-pair residuals. Both use physical column variance. Only the latter replaces empirical correlations with normalized H4 distance covariance. Each fine-tunes eight epochs, 16 clips per update, first 24 frames, 1024 cases. Recompute labels on each policy's causal history. Train on empty, selected and random prefix marginal gains. Use minimum development analytical trajectory MSE over 32 frames. Seed 3107 uses 160 evaluation cases. Seed 8131 repeats both fusion arms on the first 64. Primary comparison real1 minus dist1, followed by comparisons with continued and unchanged score. PSNR is the case mean of warm frame PSNR. Report SSIM and common unmeasured MAE separately.

Use bash scripts/run_seu_casl.sh submit flow-student-belief-fusion-ARM gpu-L20 with ARM ref, pilot, expand, continue1, real1, dist1, real2 or dist2. Parent IDs are pinned to this study. Each new invocation creates a new output. Use the original allocation for scheduler continuation. Review queue before any submission. Each epoch and each case have independent receipts. The CPU reduction belief-fusion reads the pinned completed jobs. Its index.csv addresses actions.bin in order, one little-endian uint64 per frame, sum of binomial(col_i,i+1) over 14 sorted zero-based angles. No patient filenames in exports.

## Reusable screening after shared references exist

Use the official JAX environment and an allocated node. Pass a fresh output directory with revision.txt containing the checked-out SHA, alongside flow-student-belief-fusion-ref-1977700. The optional candidate directory contains masks/<case stem>.npz with boolean mask [min(N,64),112] including the cold frame and a same-stem JSON receipt. Include sha256 (npz), case (name including .hdf5), seed (cold seed), shared (digest of ref model_run), source (third return of cross_lock.read on that ref), git (40 hex), config and weights (64 hex). Hash the actual producer configuration and weights. A receipt binds provenance, not proof of causal acquisition. Reuse the same output and same arguments after interruption.

```bash
python -m cognitive_ultrasound.fusion_quick "$out" "$data" "$PWD/checkpoints/official" --count 64 --steps 16 --candidate "method=$method_dir"
```

The optional --indices-file ids.json accepts an ordered JSON array of at least two distinct integer indices in [0,count). Frozen stress does not allow this option. Both the original case IDs and order are preserved. For an audit use --count 64 --indices-file ids.json --steps 50 and a new output. The selected indices and hashes enter the receipt.

Pass --steps 16 50 for both. The stress task tests the three predeclared learned policies and reads existing 50-step archives without regenerating them. Original fixed trajectories for common F0 and score at 16 are verified and reused from 1978013. Wall times for fresh runs and historical timing are distinct. No checkpoint selection from these diagnostics.

## Execution and reuse

Pilot and expand were replaced by pilot2 and expand2 after an input audit import bug. The 32-case pilot2 is 1977984. The 64-case expand2 is 1978013. The exact trajectory benchmark (engine 1977858, graph repair 1977985) and matched one-step branches (history 1978014) use the same held files. Do not requeue duplicates. The benchmark's F0 graph records are in the original log. The score head uses scatter/gather in place of advanced indexing during capture.

For a streaming caller load the frozen model and policy in eval mode, pass the float64 kernel on the model device, and reuse the same planner for successive videos. One owner per CUDA stream. Start with [1,2,112,112] FP32 cold posterior samples, [1,112] boolean cold mask, and [1,112,112] FP32 measured values on the model device. Send the returned host action before obtaining each observation. The caller provides [1,112,112] sparse float32 values on device. Observe the original [-1,1] normalization. Unmeasured entries are masked again. A new start resets the RNG. Clone snapshots before another replay. Only graph buffers have static addresses, the allocator and optional diagnostics can allocate separately.

```python
from cognitive_ultrasound.fusion_online import OnlinePlanner
planner = OnlinePlanner(model, head, p, graph=True)
action = planner.start(name, cold_pair, cold_mask, cold_measurement)
for _ in range(n_frames - 1):
    measured = device_acquire(action)
    action = planner.update(measured, action)
```

For final evaluation the committed CHOICE is disabled until a single pre-test candidate is locked. After explicit authorization commit one tuple of arm, verified checkpoint SHA256 and shared-study digest in fusion_final.py. The only submission command is bash scripts/run_seu_casl.sh submit flow-student-belief-fusion-final gpu-A6000. Use 3 full pilot videos from test, reuse accepted results. Compare original F0 masks, historical all-frame quality and all segments, and candidate decisions and decision-relevant particle states versus eager. A failed graph process falls back to a new eager process. Read mode.json, individual action receipts and any graph-fallback.txt. F0 and native reports include the first frame, unlike the 160-case validation protocol. The pilot never selects a checkpoint. This is a historically used test fold.

Quick screening compares 4 and 16 guided updates across the same warm interval as 50. Pilot uses archived HSET F0, score, structured and both fixed planners. Require matching signs of all average PSNR differences vs F0, mean absolute gap error at most 0.05 dB and case sign agreement at least 70%. Check on the new first 64 using four shared references. Never choose a different step count using the latter data. Warm times synchronize through host output. First warm time includes tracing when needed. Cached 50-step routines may lack complete wall time. Report missing boundaries explicitly. No replacement of formal 50-step evaluation.
