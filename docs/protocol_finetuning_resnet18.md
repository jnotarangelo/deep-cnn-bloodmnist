# Fine-tuning protocol — ResNet-18 on BloodMNIST

This document describes the **transfer-learning protocol** applied to a pretrained ResNet-18: three strategies of increasing flexibility (frozen backbone, partial fine-tuning of `layer4` + head, full fine-tuning). The results are summarized in `docs/results_summary.md`.

Companion notebooks: `notebooks/04-transfer_learning_ResNet18.ipynb` (frozen and partial fine-tuning) and `notebooks/05-fine-tuned_all_ResNet18.ipynb` (full fine-tuning).

---

## 1. Base model and input protocol

- **Model**: `torchvision.models.resnet18` with **ImageNet-1K weights** (`ResNet18_Weights.IMAGENET1K_V1`), 11,180,616 parameters in total.
- **Classification head replaced manually**: `model.fc = nn.Linear(512, 8)` — the original 512→1000 ImageNet head is discarded, the new 512→8 head is randomly initialized.
- **Input size**: **28×28** (the native BloodMNIST size), not the default 224×224. The preprocessing attached to the weights is overridden:

  ```python
  preprocess = WEIGHTS.transforms()
  preprocess.resize_size = [28, 28]
  preprocess.crop_size   = [28]
  ```

- **Normalization**: ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) are retained, since the pretrained filters were calibrated on ImageNet-normalized inputs.
- **Data augmentation** (train split only): same pipeline as the augmented SimpleCNN runs — horizontal/vertical flips, rotation 15°, affine (translate 0.1, scale 0.9–1.1), color jitter (0.2, 0.2) — with **estimated-background fill** ≈ `(0.9373, 0.8196, 0.7529)`. The model preprocessing is appended **last** in the transform chain.
- **Batch size**: 128. **Seed**: 42. **Epoch budget**: 250 epochs, validation every `eval_every = 5` epochs.

> **Caveat**: after the network's 32× total downsampling, a 28×28 input leaves a final 1×1 feature map — the pretrained filters see very little spatial content. A 224×224 variant is a possible future experiment.

## 2. Strategy A — Frozen backbone (feature extractor)

Everything is frozen (even BatchNorm) except the new classification head. Only the head learns.

```python
model = build_resnet18().to(device)       # ResNet-18 + new fc(512→8)
for p in model.parameters():
    p.requires_grad = False
for p in model.fc.parameters():
    p.requires_grad = True

optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
```

- **Trainable parameters**: 4,104 / 11,180,616 (the head only).
- `train(..., freeze=True)`: BatchNorm layers are kept in **eval mode** during training, so their running statistics are not updated on BloodMNIST — the ImageNet statistics are preserved.
- Run name: `ResNet18_transfer_frozen`.

**When to use it**: small datasets, limited compute, lowest overfitting risk. The assumption is that ImageNet features are generic enough to be reused as-is.

## 3. Strategy B — Partial fine-tuning (`layer4` + head)

The deepest residual block (`layer4`) is unfrozen alongside the head; earlier layers stay frozen. Two learning rates: small steps for the pretrained block, larger steps for the new head.

```python
model = build_resnet18().to(device)
for p in model.parameters():
    p.requires_grad = False
for p in model.layer4.parameters():
    p.requires_grad = True
for p in model.fc.parameters():
    p.requires_grad = True

optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 1e-4},  # pretrained: small steps
    {"params": model.fc.parameters(),     "lr": 1e-3},  # new head: learns faster
])
```

- **Trainable parameters**: 8,397,832 / 11,180,616.
- Run name: `ResNet18_transfer_ft4`.

**Rationale**: the deepest layers encode the most task-specific features; adapting them to blood-cell morphology while keeping low-level ImageNet filters (edges, textures) frozen is a good trade-off between flexibility and preservation of pretrained knowledge.

## 4. Strategy C — Full fine-tuning

All parameters are trainable, with **discriminative learning rates**: the deeper (more task-specific) the layer, the larger its learning rate; the earlier (more generic) the layer, the smaller. A light weight decay (1e-4) regularizes all groups.

```python
model = build_resnet18().to(device)
for p in model.parameters():
    p.requires_grad = True

optimizer = torch.optim.Adam([
    {"params": model.conv1.parameters(),  "lr": 1e-5, "weight_decay": 1e-4},
    {"params": model.bn1.parameters(),    "lr": 1e-5, "weight_decay": 1e-4},
    {"params": model.layer1.parameters(), "lr": 1e-5, "weight_decay": 1e-4},
    {"params": model.layer2.parameters(), "lr": 1e-5, "weight_decay": 1e-4},
    {"params": model.layer3.parameters(), "lr": 3e-5, "weight_decay": 1e-4},
    {"params": model.layer4.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
    {"params": model.fc.parameters(),     "lr": 1e-3, "weight_decay": 1e-4},
])
```

- **Trainable parameters**: 11,180,616 / 11,180,616.
- Run name: `ResNet18_finetuned`.

## 5. Summary of the three strategies

| strategy | trainable params | learning rates | run name | notebook |
|---|---|---|---|---|
| A. Frozen backbone | 4,104 (head only) | head: 1e-3 | `ResNet18_transfer_frozen` | `04` |
| B. Partial FT (`layer4` + head) | 8,397,832 | layer4: 1e-4, head: 1e-3 | `ResNet18_transfer_ft4` | `04` |
| C. Full fine-tuning | 11,180,616 (all) | 1e-5 (early layers) → 1e-3 (head), wd 1e-4 | `ResNet18_finetuned` | `05` |

All three strategies share the same data pipeline, augmentation, batch size, epoch budget (250), evaluation protocol (best val macro-F1 checkpoint, test evaluated once) and seed (42), so the comparison isolates the **fine-tuning strategy** as the only varying factor. See `docs/results_summary.md` for the outcomes.
