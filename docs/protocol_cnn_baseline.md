# Experimental protocol — CNN baseline (SimpleCNN)

This document describes the **common protocol** for all baseline runs, so that comparisons (baseline vs augmentation, then vs transfer learning) are fair. The architecture itself is documented in `docs/baseline.md`.

---

## 1. Data

- **Dataset**: BloodMNIST (MedMNIST), 8 blood cell classes, RGB 28×28 images.
- **Official MedMNIST splits** (never a custom resplit):

| split | size | role |
|---|---|---|
| train | 11,959 | training only |
| val | 1,712 | model selection (best checkpoint, early stopping) |
| test | 3,421 | final evaluation, **once only**, on the best model |

- Labels are flattened from `(N, 1)` to `(N,)` (as expected by `CrossEntropyLoss`).
- **No-leakage rule**: no statistic (normalization, class weights) is computed anywhere but on the train split; the test set is only used for the final evaluation, never in hyperparameter decisions.

## 2. Preprocessing

- **Baseline** (`augment=False`): `ToTensor()` only → pixels in [0, 1]. Applied to all 3 splits.
- **Augmented** (`augment=True`): augmentation applied **only to the train split**, on the fly in `__getitem__` (so different every epoch): `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `RandomRotation(15°)`, `RandomAffine(translate 0.1, scale 0.9–1.1)`, `ColorJitter(0.2, 0.2)`, then `ToTensor()`. Val and test use `eval_transform()` = `ToTensor()` only. No val/test leakage.
- **No normalization** (mean/std) for now — optional improvement documented in `docs/next_steps.md` (per-channel stats computed on the train split only: mean `[0.7943, 0.6597, 0.6962]`, std `[0.2156, 0.2416, 0.1179]`).
- DataLoaders: batch size 128, `shuffle=True` for the train split only.

## 3. Model and optimization

- **Model**: `SimpleCNN` (`models/SimpleCNN.py`), 127,464 parameters, conv weights initialized with Xavier uniform. A single model instance per notebook.
- **Loss**: standard `CrossEntropyLoss` (optional class-weighted version, see `docs/next_steps.md` — "balanced" weights `w_c = N / (C · n_c)` computed on the train split).
- **Optimizer**: Adam, lr = 1e-3 (constant for now; scheduling optional, see the LR discussion).

## 4. Metrics

- **Macro-F1** and **balanced accuracy** (sklearn), chosen because the classes are imbalanced (train: from 849 to 2,330 images per class, ratio ≈ 2.7).
- Computed **once per epoch** on the concatenated predictions of the whole epoch (shape `(N,)`), not as an average of per-batch metrics.
- Epoch loss = sum of batch losses weighted by batch size (`cumloss / count`), so the smaller last batch is correctly weighted.
- TensorBoard tags: `Loss/`, `F1Macro/`, `BalancedAccuracy/` with `train`/`val` suffixes. History keys: `train_loss`, `train_f1_macro`, `train_bal_acc`, `val_epoch`, `val_loss`, `val_f1_macro`, `val_bal_acc`, `run_name`.

## 5. Training loop (`train.py`)

- Automatic device: CUDA > MPS > CPU (`get_device()`).
- Validation evaluation every `eval_every = 10` epochs and at the last epoch.
- **Checkpointing** (`checkpoint_dir`):
  - `<run>_best.pt` whenever the **val macro-F1** improves (model selection; the checkpoint contains the `best_f1` key);
  - `<run>_last.pt` every `checkpoint_every = 20` epochs and at the end (resume via `resume_from`, `start_epoch = epoch + 1`);
  - `<run>.pt` = weights only (state_dict) at the end.
- **Test evaluation**: in the notebook, after training, load `<run>_best.pt` into the model (`load_checkpoint(..., model=model)`) then evaluate the test set **once**. Never report the last-epoch model's metrics in place of the best model's.

## 6. Run management

- One run per notebook, fixed `run_name` (`SimpleCNN_baseline`, `SimpleCNN_augmented`).
- **Before each run**: clean up, to avoid new TensorBoard events merging with old ones and stale checkpoints (possibly with old keys) polluting the folder:

  ```bash
  rm -rf runs/<run_name> checkpoints/<run_name>* outputs/<run_name>*
  ```

- TensorBoard: `tensorboard --logdir runs` → http://localhost:6006.

## 7. Rules for comparing runs

So that baseline vs augmentation (and later vs transfer learning) is interpretable:

1. **Same protocol on both sides**: same model, same loss, same optimizer/lr, same batch size, same val/test preprocessing; only the tested variable changes (e.g. `augment` True/False).
2. **Same epoch budget** (or identical early stopping) — to be harmonized: currently 100 (baseline) vs 1000 (augmented).
3. Compared metrics = **test of the best val checkpoint**, not of the last model.
4. The test set is only looked at at the end; every decision (run choice, hyperparameter) is made on the val split.
5. Reproducibility: seed to be set (`torch`/`numpy`/`random`) — not in place yet, to be added at the top of each notebook. On MPS, near-exact reproducibility (a few non-deterministic ops).

## 8. Results (to fill in)

| run | epochs | best val F1 (epoch) | test macro-F1 | test balanced acc |
|---|---|---|---|---|
| SimpleCNN_baseline | 500 | 0.9359 (100)| 0.9209| 0.9195|
| SimpleCNN_augmented | 500 | 0.9620 (480)| 0.9500| 0.9516|
