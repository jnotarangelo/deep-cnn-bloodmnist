# Baseline — SimpleCNN from scratch on BloodMNIST

Summary of the baseline setup: a single CNN defined from scratch (`SimpleCNN`), trained on BloodMNIST. The experimental protocol shared by all baseline runs is described in `docs/protocole_cnn_baseline.md`.

## 1. Design choices

| Element | Choice | Why |
|---|---|---|
| Data | BloodMNIST (MedMNIST) — 8 blood cell classes, 28×28 images, ~17,000 images (train 11,959 / val 1,712 / test 3,421) | Medical domain, small enough to iterate quickly |
| Experiment tracking | **TensorBoard** (not MLflow) | MLflow depends on `cryptography`, not installable on Intel Mac in our env. TensorBoard is already part of the project plan |
| Entry point | Notebooks `dataops/train_baseline.ipynb` (no augmentation) and `dataops/data_augmentation.ipynb` (augmented train split) | Allows producing plots and explaining the approach |

## 2. Files in place

- `models/SimpleCNN.py` — the baseline network (`SimpleCNN`, 127,464 parameters)
- `train.py` — training utilities: `get_device()` (CUDA > MPS > CPU), `train()` (training loop + periodic evaluation + TensorBoard logging + checkpointing), `save_model()` / `save_checkpoint()` / `load_checkpoint()`, and `compute_metrics()` (macro-F1, balanced accuracy)
- `src/deep_cnn_bloodmnist/data.py` — `load_dataloaders()` returning the BloodMNIST train/val/test loaders (optional augmentation on the train split via `augment=True`)
- `dataops/train_baseline.ipynb` — baseline run: data + model + training wired together, plots the curves, evaluates the test set on the best checkpoint
- `dataops/data_augmentation.ipynb` — same, with data augmentation on the train split
- `runs/` — TensorBoard logs (`tensorboard --logdir runs`, then http://localhost:6006)
- `checkpoints/` — saved weights and training checkpoints (both folders are gitignored)

## 3. Architecture of the `SimpleCNN` network

Fully self-contained network, defined from scratch: **3 convolutional layers (16, 32, then 32 filters) + 4 linear layers**, i.e. **127,464 parameters**.

### Detailed diagram

```mermaid
flowchart TD
    IN["Input: BloodMNIST image<br/>3 × 28 × 28"]

    subgraph FE["Feature block — feature extractor"]
        direction TB
        C1["Conv2d 3 → 16<br/>3×3 kernel, padding 1"]
        R1["ReLU"]
        P1["MaxPool 2×2"]
        C2["Conv2d 16 → 32<br/>3×3 kernel, padding 1"]
        R2["ReLU"]
        P2["MaxPool 2×2"]
        C3["Conv2d 32 → 32<br/>3×3 kernel, no padding"]
        C1 -->|"16 × 28 × 28"| R1
        R1 -->|"16 × 28 × 28"| P1
        P1 -->|"16 × 14 × 14"| C2
        C2 -->|"32 × 14 × 14"| R2
        R2 -->|"32 × 14 × 14"| P2
        P2 -->|"32 × 7 × 7"| C3
    end

    FL["Flatten<br/>32 × 5 × 5 = 800"]

    subgraph CL["Classifier block — classifier"]
        direction TB
        L1["Linear 800 → 128"]
        R3["ReLU"]
        L2["Linear 128 → 64"]
        R4["ReLU"]
        L3["Linear 64 → 32"]
        R5["ReLU"]
        L4["Linear 32 → 8"]
        L1 -->|"128"| R3
        R3 -->|"128"| L2
        L2 -->|"64"| R4
        R4 -->|"64"| L3
        L3 -->|"32"| R5
        R5 -->|"32"| L4
    end

    OUT["Output: 8 logits<br/>(1 per cell class)"]

    IN -->|"3 × 28 × 28"| C1
    C3 -->|"32 × 5 × 5"| FL
    FL -->|"800"| L1
    L4 -->|"8"| OUT

    classDef input fill:#dbeafe,stroke:#3b82f6,stroke-width:2px;
    classDef conv fill:#fee2e2,stroke:#ef4444,stroke-width:2px;
    classDef act fill:#fef9c3,stroke:#eab308,stroke-width:2px;
    classDef pool fill:#ffedd5,stroke:#f97316,stroke-width:2px;
    classDef flat fill:#f3e8ff,stroke:#a855f7,stroke-width:2px;
    classDef fc fill:#dcfce7,stroke:#22c55e,stroke-width:2px;
    classDef output fill:#cffafe,stroke:#06b6d4,stroke-width:2px;

    class IN input;
    class C1,C2,C3 conv;
    class R1,R2,R3,R4,R5 act;
    class P1,P2 pool;
    class FL flat;
    class L1,L2,L3,L4 fc;
    class OUT output;
```

**Color legend:**

| Color | Layer type |
|---|---|
| Blue | Input |
| Red | Convolution |
| Yellow | Activation (ReLU) |
| Orange | Pooling (MaxPool) |
| Purple | Flatten |
| Green | Linear (fully connected) layer |
| Cyan | Output |

The labels on the arrows show the **tensor shape** flowing through that point of the network.

### Parameter breakdown

```mermaid
pie title Breakdown of the network's 127,464 parameters
    "lin1 (800→128)" : 102528
    "conv3 (32→32)" : 9248
    "lin2 (128→64)" : 8256
    "conv2 (16→32)" : 4640
    "lin3 (64→32)" : 2080
    "conv1 (3→16)" : 448
    "lin4 (32→8)" : 264
```

The first linear layer `lin1` alone accounts for ~80% of the parameters: it is the bridge between the 800 extracted features and the classifier.

### Compact text diagram

```
Input (3×28×28)
   │
   ▼
Conv2d(3→16, 3×3, pad 1) + ReLU + MaxPool(2)    →  16×14×14
   │
   ▼
Conv2d(16→32, 3×3, pad 1) + ReLU + MaxPool(2)   →  32×7×7
   │
   ▼
Conv2d(32→32, 3×3, no padding)                 →  32×5×5
   │
   ▼
Flatten                                         →  800
   │
   ▼
Linear(800→128) + ReLU                          →  128
   │
   ▼
Linear(128→64) + ReLU                           →  64
   │
   ▼
Linear(64→32) + ReLU                            →  32
   │
   ▼
Linear(32→8)                                    →  8 classes (logits)
```

### Layer and parameter details

| Layer | Configuration | Output | Parameters |
|---|---|---|---|
| `conv1` | Conv2d(3→16, 3×3, padding=1) + ReLU + MaxPool(2×2) | 16×14×14 | 448 |
| `conv2` | Conv2d(16→32, 3×3, padding=1) + ReLU + MaxPool(2×2) | 32×7×7 | 4,640 |
| `conv3` | Conv2d(32→32, 3×3, no padding) | 32×5×5 | 9,248 |
| `lin1` | Linear(800→128) + ReLU | 128 | 102,528 |
| `lin2` | Linear(128→64) + ReLU | 64 | 8,256 |
| `lin3` | Linear(64→32) + ReLU | 32 | 2,080 |
| `lin4` | Linear(32→8) | 8 | 264 |
| **Total** | | | **127,464** |

Parameter count formulas — convolution: `(C_in × C_out × k × k) + C_out` (bias); linear layer: `(in × out) + out`.

### Details

- Convolution weights initialized with **Xavier uniform** (`xavier_uniform_`).
- The network head is split into two explicit blocks: `feature` (feature extractor) and `classifier` (classifier) — handy for probing later (hooks on `feature`).
- Loss: `CrossEntropyLoss`; optimizer: Adam (lr = 1e-3); batch size: 128.

## 4. Training

- Loop in `train.py` (`train()`). The device is chosen automatically by `get_device()` (CUDA, else MPS on Apple Silicon, else CPU); the model and every batch are moved to it.
- TensorBoard run directory: `runs/<run_name>/`, where `run_name` is a parameter (default `<model.name>_<timestamp>`), so each run is easy to find (`tensorboard --logdir runs`). Before rerunning with the same `run_name`, delete `runs/<run_name>/` and `checkpoints/<run_name>*` — otherwise the new TensorBoard events merge with the old ones.
- Periodic evaluation on the validation set every `eval_every` epochs (default 10) and at the last epoch.
- Metrics are computed **once per epoch** on the concatenated predictions of the whole epoch (shape `(N,)`), not averaged per batch: **macro-F1** and **balanced accuracy** (sklearn), chosen because BloodMNIST classes are imbalanced. Logged to TensorBoard as `Loss/`, `F1Macro/`, `BalancedAccuracy/` with `train`/`val` suffixes, and returned in the `history` dict (`train_loss`, `train_f1_macro`, `train_bal_acc`, `val_epoch`, `val_loss`, `val_f1_macro`, `val_bal_acc`, `run_name`).
- Checkpointing: with `checkpoint_dir` set, `train()` saves `<run_name>_last.pt` every `checkpoint_every` epochs (default 20, and at the last epoch; weights + optimizer + epoch + history + `best_f1`), `<run_name>_best.pt` whenever the validation **F1 macro** improves, and the final weights as `<run_name>.pt` (state_dict only). Resume with `resume_from=...`; `save_model()` / `load_checkpoint()` handle saving and reloading.
- The notebooks plot the curves from the returned `history` (`val_*` keys), save them to `outputs/`, then evaluate the **test set once, on the best checkpoint** (`load_checkpoint("checkpoints/<run_name>_best.pt", model=model)`), not on the last-epoch model.

## 5. Planned next steps

See `docs/protocole_cnn_baseline.md` for the shared experimental protocol and `docs/next_steps.md` for optional improvements (input normalization, weighted cross-entropy).

1. Transfer learning with at least 2 pre-trained networks (ImageNet), transfer done manually.
2. Comparison of frozen model vs fine-tuning.
3. Impact of sample size (down to 1% of the data).
4. Probing (hooks + probes) and interpretability (saliency or CAM).
