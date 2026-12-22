# Results summary — BloodMNIST classification

Consolidated results of all retained experiments. Protocols are detailed in `docs/protocol_cnn_baseline.md` (SimpleCNN) and `docs/protocol_finetuning_resnet18.md` (ResNet-18). All metrics are computed on the **test split** (3,421 images), on the **best validation macro-F1 checkpoint** of each run, evaluated once. Seed 42 everywhere.

All numbers below can be **regenerated automatically** by running `notebooks/07-conclusion.ipynb`, which reloads every best checkpoint and re-evaluates it on the test split.

---

## 1. Global performance

| run | epochs | best val F1 (epoch) | test macro-F1 | test balanced acc |
|---|---:|---:|---:|---:|
| SimpleCNN_baseline | 500 | 0.9280 (460) | 0.9215 | 0.9199 |
| SimpleCNN_augmented_fill0_rot15 | 500 | 0.9629 (370) | 0.9498 | 0.9477 |
| SimpleCNN_augmented_fillBG_rot15 | 500 | 0.9644 (420) | **0.9526** | **0.9516** |
| ResNet18_transfer_frozen | 250 | 0.8043 (200) | 0.7950 | 0.7858 |
| ResNet18_transfer_ft4 | 250 | 0.8937 (220) | 0.8854 | 0.8815 |
| ResNet18_finetuned | 250 | 0.9603 (210) | 0.9482 | 0.9469 |

**Main takeaways**:

- **Data augmentation helps a lot**: +0.028 test macro-F1 for SimpleCNN (0.9215 → 0.9498 with black fill). Filling with the estimated background color instead of black gives a small additional gain (+0.003, 0.9526) — a difference small enough that repeated seeds would be needed to confirm its robustness.
- **Frozen ResNet-18 underperforms the from-scratch SimpleCNN** (0.7950 vs 0.9215): ImageNet features, computed on 28×28 inputs that leave a 1×1 final feature map, are not directly transferable to blood-cell morphology.
- **Fine-tuning closes the gap**: partial fine-tuning (0.8854) then full fine-tuning (0.9482) bring ResNet-18 to the level of the augmented SimpleCNN (0.9526). The best overall result is the **augmented SimpleCNN with background fill (0.9526)**.

## 2. Per-class analysis

Test F1-score per class, recomputed for **all** runs by `notebooks/07-conclusion.ipynb`:

| class | SimpleCNN baseline | SimpleCNN fill0 | SimpleCNN fillBG | ResNet18 frozen | ResNet18 ft4 | ResNet18 full FT |
|---|---:|---:|---:|---:|---:|---:|
| basophil | 0.882 | 0.913 | 0.944 | 0.641 | 0.814 | 0.906 |
| eosinophil | 0.980 | 0.990 | 0.990 | 0.903 | 0.974 | 0.993 |
| erythroblast | 0.932 | 0.968 | 0.963 | 0.846 | 0.883 | 0.971 |
| immature granulocytes | 0.849 | 0.896 | 0.903 | 0.668 | 0.802 | 0.903 |
| lymphocyte | 0.922 | 0.944 | 0.939 | 0.836 | 0.892 | 0.955 |
| monocyte | 0.856 | 0.918 | 0.918 | 0.579 | 0.788 | 0.888 |
| neutrophil | 0.956 | 0.970 | 0.968 | 0.908 | 0.938 | 0.969 |
| platelet | 0.995 | 0.999 | 0.996 | 0.978 | 0.993 | **1.000** |

### Classes well classified (all models)

- **Platelet** (F1 ≥ 0.995, perfect 1.000 for the fine-tuned ResNet-18): very distinctive small fragments, easy to separate.
- **Eosinophil** (≥ 0.980) and **neutrophil** (≥ 0.956): distinctive granule appearance.
- **Erythroblast** (≥ 0.932).

### Classes that remain hard (all models)

- **Immature granulocytes**: the weakest class almost everywhere (0.849–0.903).
- **Monocyte** (0.856–0.918) and **basophil** (0.882–0.944).

These three are all **white-cell classes with similar morphology** — the confusion matrices show they are mostly confused with each other. Augmentation helps them the most (e.g. monocyte: 0.856 → 0.918), which suggests their difficulty comes partly from limited intra-class variability in the training data rather than from the model capacity. The frozen ResNet-18 struggles with them the most (monocyte 0.579, basophil 0.641): its ImageNet features, never adapted, separate these classes poorly — and fine-tuning is what fixes it (ft4, then full FT).

## 3. Interpretability — what the model looks at (Grad-CAM)

Saliency maps and Grad-CAM on the SimpleCNN (notebooks `03a` and `03b`, module `src/deep_cnn_bloodmnist/interpretability.py`):

- **Saliency**: the pixels supporting the decision are mostly located **on the blood cells**, as expected — this is consistent across fill strategies.
- **Grad-CAM with black fill** (`03a`): for several classes (basophil, eosinophil, erythroblast, immature granulocytes), the **image borders are the hottest regions while the cell itself stays cold**. The likely cause is an **artifact of data augmentation**: rotation/affine fill uncovered pixels with black (0), whereas the real background is light — the network may have learned to rely on these artificial dark borders rather than on cell morphology.
- **Grad-CAM with background fill** (`03b`): the hot regions move **onto the cell** for eosinophil and erythroblast, but basophil and immature granulocytes **still rely on the borders**, and lymphocyte starts using them (consistent with its recall drop in that run).
- **Caveat**: the last convolutional feature map is only 5×5, so the CAM is coarse and border effects are amplified when upsampled to 28×28.

**Link with per-class results**: the classes whose Grad-CAM stays on the borders (basophil, immature granulocytes) are exactly the classes the model confuses the most. Learning from borders instead of morphology is a plausible explanation for their lower scores.

## 4. Probing — where is the information encoded?

Linear probes trained on frozen intermediate activations (notebooks `06a` and `06b`, module `src/deep_cnn_bloodmnist/probing.py`; validation macro-F1, random-weight control included).

**SimpleCNN** (on the background-fill model): the probe score rises steadily with depth — `conv1` 0.54 → `pool2` 0.79 → `conv3` 0.85 → `lin1` 0.94 → `lin3` 0.96 — while the random-weight control stays much lower (0.33–0.71), so the rise reflects genuinely learned features. Per class: **eosinophil and platelet are already linearly separable at `conv1`**, while the **white-cell classes only become separable between `conv3` and `lin1`**. The classes that become separable late are exactly the ones the full model still confuses.

**Fine-tuned ResNet-18**: the profile rises monotonically to `layer4` (0.78 → 0.96), and the `fc` probe (0.957) matches the model's own validation macro-F1 (0.960), as expected for a linear re-weighting of logits. White-cell classes become separable **earlier than in SimpleCNN** (from `layer2` on).

## 5. Limitations and open questions

- **Cross-family comparisons** mix architecture, preprocessing and training-budget differences.
- **All ResNet-18 results use 28×28 inputs**; whether 224×224 inputs would close the remaining gap with the augmented SimpleCNN is untested. The possibility of changing the size of the first layer kernel (7 by default) is also an option.
- **Background-fill vs black-fill** difference (+0.003 test F1) is small; repeated seeds would be needed to assess robustness.
- The **border-learning artifact** revealed by Grad-CAM is only partially fixed by background fill; other remedies (e.g. padding strategies, larger inputs) remain open.
- As the classes are imbalanced, a weighted CrossEntropyLoss would be worth testing.   
