# Streaming reconstruction from 14 measured columns

Use the FP32 Torch environment with the project on PYTHONPATH. Supply a folder
containing the five original checkpoint files. Their content hashes are pinned
in `rb_online.WEIGHTS`. No dataset, previous run folder or cold posterior is
used by the stream. The model expects normalized polar data on the same grid
as the experiment. This is a research interface.

| File | Frozen source |
|---|---|
| flow.pt | 2027840, best-29.pt |
| f0.pt | 1937654, selected.pt |
| score.pt | 1977239, selected.pt |
| reader.pt | 2017792, file from selected.json |
| lag.pt | 2027094, best-20.pt |

```python
from cognitive_ultrasound.rb_online import SparseOnline

stream = SparseOnline.from_folder(weights_folder, device="cuda", graph=True)
stream.reset("example-seed", delayed=True)
for t in range(frames):
    columns = stream.plan()  # CPU int64 [14], zero-based, sorted
    measurements = acquire(columns)  # FP32 [14,112], angle first
    now, previous = stream.receive(columns, measurements)
    display(t, now)
    if previous is not None:
        replace_display(t - 1, previous)
```

Use a fresh reset for each video. The sequence seed sets the online and
initialization streams. The first frame samples columns 0,8,…,104 and uses
four conditional velocity calls. Subsequent frames use two evaluations of F0
and the score set selector. Zero samples still count as measurements.
The first and last images remain immediate. Delayed outputs arrive only from
the third measurement onward and never overwrite acquisition state.

For the locked test benchmark, use
`bash scripts/run_seu_casl.sh submit flow-student-belief-rb-online gpu-A6000`.
The job requires successful 2027840 completion, verifies archive hashes, and
loads the five files by path. The evaluator uses the original seed tokens,
masks the source before passing 14 columns to the interface and compares all
frames with a separate eager implementation. The immediate, optional lag and
host-transfer passes are timed separately. Device input includes a host mask
round trip and device gather/scatter. The additional host pass transfers
14 × 112 floats in and 112 × 112 floats out. No timing includes physical beam
acquisition, storage reads, or display rendering. Startup includes a separate
weight-loading and CUDA graph preparation report. Unchanged test cases can
be resumed by receipt.
