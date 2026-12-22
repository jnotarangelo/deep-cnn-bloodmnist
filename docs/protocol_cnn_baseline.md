# Experimental protocol — SimpleCNN baseline

This document describes the **training and evaluation protocol** of the from-scratch CNN (`SimpleCNN`). The architecture itself is documented in `docs/SimpleCNN_architecture.md`; the results are summarized in `docs/results_summary.md`.

---

## 1. Data

- **Dataset**: BloodMNIST (MedMNIST), 8 blood cell classes, RGB 28×28 images.
- **Official MedMNIST splits** (never a custom resplit):

| split | size | role |
|---|---|---|
| train | 11,959 | training only |
| val | 1,712 | model selection (best checkpoint) |
| test | 3,421 | final evaluation, **once only**, on the best model |

- Labels are flattened from `(N, 1)` to `(N,)` (as expected by `CrossEntropyLoss`).
- **No-leakage rule**: no statistic (normalization, background estimate, class weights) is computed anywhere but on the train split; the test set is only used for the final evaluation, never in hyperparameter decisions.

## 2. Preprocessing

Two preprocessing regimes are compared, everything else being equal:

- **Baseline** (`augment=False`): `ToTensor()` only → pixels in [0, 1]. Applied to all 3 splits.
- **Augmented** (`augment=True`): `ToTensor()` first, then `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `RandomRotation(15°)`, `RandomAffine(translate 0.1, scale 0.9–1.1)` and `ColorJitter(brightness 0.2, contrast 0.2)`. Augmentation is applied **only to the train split**, on the fly in `__getitem__`. Val and test use `eval_transform()` = `ToTensor()` only.

The geometric transforms (rotation, affine) leave uncovered pixels that must be filled. Two fill strategies are compared:

| fill strategy | value | notebook |
|---|---|---|
| black | `0` | `02a-data_augmentation.ipynb` |
| estimated background | ≈ `(0.9373, 0.8196, 0.7529)` (RGB) | `02b-data_augmentation.ipynb` |

The background estimate is the **per-channel median of the border pixels** (3-px band around each image) computed over the **training set only** (`estimate_background_fill()` in `src/deep_cnn_bloodmnist/data.py`). Filling with the light background color instead of black avoids introducing artificial dark borders that the network could learn to rely on (see the Grad-CAM analysis in `docs/results_summary.md`).

- DataLoaders: batch size 128, `shuffle=True` for the train split only, seeded generator for reproducibility.

## 3. Model and optimization

- **Model**: `SimpleCNN` (`models/SimpleCNN.py`), 127,464 parameters, conv weights initialized with Xavier uniform. See `docs/SimpleCNN_architecture.md` for the architecture details.
- **Loss**: standard `nn.CrossEntropyLoss()` (unweighted).
- **Optimizer**: Adam, lr = 1e-3 (constant, no scheduler).
- **Epoch budget**: 500 epochs for all documented SimpleCNN runs.

## 4. Metrics

- **Macro-F1** and **balanced accuracy** (sklearn), chosen because the classes are imbalanced (train: from 849 to 2,330 images per class, ratio ≈ 2.7).
- Computed **once per epoch** on the concatenated predictions of the whole epoch (shape `(N,)`), not as an average of per-batch metrics.
- Epoch loss = sum of batch losses weighted by batch size, so the smaller last batch is correctly weighted.
- TensorBoard tags: `Loss/`, `F1Macro/`, `BalancedAccuracy/` with `train`/`val` suffixes.

## 5. Training loop (`train.py`)

- Automatic device: CUDA > MPS > CPU (`get_device()`).
- Validation evaluation every `eval_every = 10` epochs and at the last epoch.
- **Checkpointing** (`checkpoint_dir`):
  - `<run>_best.pt` whenever the **val macro-F1** improves (model selection; the checkpoint contains the `best_f1` key);
  - `<run>_last.pt` every `checkpoint_every = 20` epochs and at the end (resume via `resume_from`);
  - `<run>.pt` = weights only (state_dict) at the end.
- **Test evaluation**: in the notebook, after training, load `<run>_best.pt` into the model then evaluate the test set **once**. Never report the last-epoch model's metrics in place of the best model's.
- **Reproducibility**: seed 42 fixed for Python, NumPy and PyTorch (`set_seed()`), plus a seeded generator for train shuffling. MPS does not guarantee bit-for-bit reproducibility.

## 6. Run management

- Every training run has an explicit `run_name`. The SimpleCNN notebooks use `SimpleCNN_baseline`, `SimpleCNN_augmented_fill0_rot15` and `SimpleCNN_augmented_fillBG_rot15`.
- **Before each run**: clean up, to avoid new TensorBoard events merging with old ones and stale checkpoints polluting the folder:

  ```bash
  rm -rf runs/<run_name> checkpoints/<run_name>* outputs/<run_name>*
  ```

- TensorBoard: `tensorboard --logdir runs` → http://localhost:6006.

## 7. Rules for comparing runs

So that baseline vs augmentation is interpretable:

1. **Same protocol on both sides**: same model, same loss, same optimizer/lr, same batch size, same val/test preprocessing; only the tested variable changes (e.g. `augment` True/False, or the fill strategy).
2. **Same epoch budget**: all documented SimpleCNN runs use 500 epochs.
3. Compared metrics = **test of the best val checkpoint**, not of the last model.
4. The test set is only looked at at the end; every decision (run choice, hyperparameter) is made on the val split.
5. Reproducibility: seed 42 in all documented runs.

## 8. Notebooks

| notebook | content |
|---|---|
| `notebooks/01-train_baseline.ipynb` | baseline training (no augmentation) |
| `notebooks/02a-data_augmentation.ipynb` | augmentation with black fill |
| `notebooks/02b-data_augmentation.ipynb` | augmentation with estimated-background fill |
| `notebooks/03a-model_interpretability.ipynb` | saliency + Grad-CAM on the black-fill model |
| `notebooks/03b-model_interpretability.ipynb` | saliency + Grad-CAM on the background-fill model |
| `notebooks/06a-probing_SimpleCNN.ipynb` | linear probing of intermediate layers |

Results are consolidated in `docs/results_summary.md`.