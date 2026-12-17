# Frozen validation replay

Run on a compute node with an importable copy of the project, NumPy, h5py and scikit-image.
Use an empty job directory immediately below the parent of the 1977700 and 1978013 outputs.

```bash
python scripts/quickshow/make_reference.py "$OUTPUT_ROOT" "$JOBDIR/locked"
python scripts/quickshow/frozen_replay.py "$JOBDIR/replay" "$POLAR" --mode replay96 --folder "$JOBDIR/locked"
```

Reissue the second command with the same paths to audit reuse. Expect 96 then zero new rows.
The CLI only reads archived predictions, checks real-frame masks, cold states and sources,
and scores warm frames. Reported device times come from the archive. Wall time measures the audit.
Keep the generated reference, receipts and scores outside Git. School CPU task name is belief-archive.
Use benchmark.py for comparisons, audit_replay.py and paired_estimator.py for matched subsamples.
Run python -m pytest -q scripts/quickshow to check the synthetic fixtures.

## Offline analytic comparison

From the repository root, point STATS to an existing private directory outside the checkout.
The first command reads a fixed 128 training cases to compute the moments. It writes a new
file only and refuses to overwrite one. Pass it explicitly to quick_project.

```bash
python scripts/quickshow/fit_statistics.py "$POLAR" configs/splits/split.yaml --output "$STATS/fit.npz"
python scripts/quickshow/quick_project.py --manifest "$REF/model_run.json" --data "$POLAR" \
  --arm "f0=$REF/actions_f0" --arm "score=$REF/actions_score" --fit "$STATS/fit.npz" --out "$REPORT"
python scripts/quickshow/read_policy.py "$EXPORT" --folder "$LOCKED"
```

Use the last command to verify an export from fusion_quick against the locked reference.
The --example option requires the separate local quick evaluation package. Git contains no
example or reference dataset. Analytic metrics cannot replace measured reconstruction quality.
