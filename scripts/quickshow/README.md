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
