# Dual sparse-stream-v1

Use the current matched training job's locked checkpoint. Never fit during timing.
Run `bash scripts/run_seu_casl.sh submit flow-student-belief-rb-rt-scoref-ID gpu-A6000`
after replacing ID with the numeric matched-scoref job. The launcher verifies ownership,
parent name and state. Active parents use afterok. Supported suffixes are scoref,
localf, jumpw, jumpf, lastw, lastf and spreadf.

Create one `rb_dual_online.OnlineDual(arm, models, reader, device, graph=True)`
per stream using frozen eval modules on a configured FP32 device. models is None for
W, otherwise (ColdFlow, StudentFlow, Strategy) with the next-risk coefficients appended
for spreadf. Configure deterministic inference as in rb_dual_time.main. For each video
call reset(key, delayed), then alternately plan() and receive(indices, samples).
The former returns 14 ascending zero-based host indices. Supply only those measured
columns in FP32 [14,112] angle by depth, range [-1,1]. Returned GPU images are
[112,112] depth by angle. Emit current image immediately. Optional prior refinement
starts with input t=2 and targets t-1. First and final images remain immediate.

## Required evidence

- cases.csv contains per-video full PSNR, SSIM, MAE, unmeasured MAE and temporal
  MAE (mean absolute difference of consecutive frame errors), including endpoints.
  Quality values reuse the locked cases after checking the action hash, projection,
  eager PSNR and replay including the recurrent state. Invalid runs cannot seal.
- summary.csv separates now and late runs. Cold spans reset, plan, reveal, optional
  ColdFlow and first image. First warm is separate. For t>=2 record synchronized
  mask decision, sparse sampling plus update and output, total time and percentiles,
  and separate density reorder frames. Whole-video wall includes all frames.
  Device inputs and images, host index handoff. No disk, physical scan or display.
  One future measurement adds one frame of waiting independent of compute time.
- startup.json separates load, graph capture and warmup. model_run.json and device.json
  bind protocol, source, hardware, weights and exclusions. run.json holds mean quality,
  wall and verification counts. Per-video timing records stay in cases/.
  For other protocols leave unsupported values null and state why. If an archived
  cold state was used, mark the cache and leave unmeasured cold time null, never zero.
