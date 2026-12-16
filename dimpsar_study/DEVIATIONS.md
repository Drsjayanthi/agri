# Deviations from the frozen protocol

Record every change after `freeze.py`, before re-freezing. Each entry needs: date, item, reason, whether any
result already exists, and who approved it.

## 2026-12-14: cuBLAS determinism in train.py

- Item changed: `train.py`. Added `os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")` before torch is
  imported.
- Reason: a smoke-test run printed PyTorch's warning that cuBLAS operations are not deterministic without this
  setting. The pre-registration (section 5) states that reruns are expected to be reproducible, and that requires
  the setting. The change does not alter the model, data, hyper-parameters, seeds, splits or analyses.
- Results that already exist: one partial smoke-test run (main, efficientnet_b0, seed 0) written with the warning.
  It was stopped at epoch 14 and its output folder was deleted. It is not part of the study and no result from it
  is reported.
- Approved by: the study author, in the chat, 2026-12-14. Re-frozen with `python freeze.py --refreeze` after this
  entry was written.

## 2026-12-16: threshold analysis uses the frozen primary groups

- Items changed: `threshold_sensitivity.py` and `evaluate_extra.py` (threshold analyses), and the wording of A5 in
  `PREREGISTRATION.md`. The primary analyses (Q1, Q2 main comparisons, the audit and all training splits) are unchanged.
- Reason: the threshold stage stopped at its consistency check. At the primary setting, regrouping the cleaned images
  gave 57 naive-test twin images and 242 multi-image groups, while the frozen groups in splits.csv (and the audit) give
  54 and 240. Regrouping does not reproduce the groups the training used, most likely because grouping depends on the
  order of the images and on images removed before grouping. The frozen groups are correct for the training splits, so
  the primary threshold row now uses them. The regrouped primary result is kept as a diagnostic row. The other two
  settings are still recomputed.
- Results that already exist: the 80 training runs and cross-scoring are complete. The threshold stage produced
  only the diagnostic output described above. No evaluation output exists yet.
- Approved by: the study author, in the chat, 2026-12-16.
