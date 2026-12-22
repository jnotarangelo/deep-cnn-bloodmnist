# Deep CNN on BloodMNIST

A first end-to-end deep-learning project in PyTorch: classify the 8 blood-cell classes of
[BloodMNIST](https://medmnist.com/) (MedMNIST, 28×28 RGB images; official splits of
11,959 train / 1,712 val / 3,421 test images) with a CNN built from scratch, then with an
ImageNet-pretrained ResNet-18 — plus interpretability (saliency, Grad-CAM) and probing
analyses.

## Results at a glance

Test-split scores of the best-validation checkpoint of each run (macro-F1, seed 42).
All numbers are recomputed automatically by `notebooks/07-conclusion.ipynb` from the saved
checkpoints:

| run | epochs | best val macro-F1 (epoch) | test macro-F1 | test balanced acc |
|---|---:|---:|---:|---:|
| SimpleCNN baseline | 500 | 0.9280 (460) | 0.9215 | 0.9199 |
| SimpleCNN + augmentation, black fill | 500 | 0.9629 (370) | 0.9498 | 0.9477 |
| **SimpleCNN + augmentation, background fill** | 500 | 0.9644 (420) | **0.9526** | **0.9516** |
| ResNet-18, frozen backbone | 250 | 0.8043 (200) | 0.7950 | 0.7858 |
| ResNet-18, fine-tuned `layer4` + head | 250 | 0.8937 (220) | 0.8854 | 0.8815 |
| ResNet-18, fully fine-tuned | 250 | 0.9603 (210) | 0.9482 | 0.9469 |

**Takeaways**

- Data augmentation is the biggest single win (+0.03 test macro-F1 over the baseline).
  Filling the pixels uncovered by rotation/affine with the estimated background color
  (instead of black) adds a small further gain and removes most of a border-learning
  artifact highlighted by Grad-CAM.
- A frozen ImageNet ResNet-18 does **not** transfer at 28×28 inputs (the network's 32×
  downsampling leaves a 1×1 final feature map): 0.795 vs 0.9215 for the from-scratch CNN.
- Fine-tuning closes the gap (0.9482), but the small from-scratch CNN (127k parameters)
  remains the best model of the project (0.9526).
- All models share the same blind spot: the three morphologically close white-cell classes
  (immature granulocytes, monocyte, basophil).

## What I did

- **Baseline**: `SimpleCNN`, a small CNN defined from scratch (3 conv + 4 linear layers,
  127,464 parameters, Xavier init), trained for 500 epochs — a fully controlled architecture.
- **Data augmentation**: flips, rotation ±15°, affine, color jitter, applied to the train
  split only; two fill strategies for uncovered pixels compared (black vs estimated
  background color, computed from train-set border pixels).
- **Manual transfer learning** with an ImageNet-pretrained ResNet-18 (classification head
  replaced manually, inputs kept at the native 28×28 with ImageNet normalization): frozen
  backbone vs partial fine-tuning (`layer4` + head) vs full fine-tuning with
  discriminative learning rates.
- **Interpretability**: saliency maps and Grad-CAM on the SimpleCNN — showed that
  black-filled augmentation makes the model rely on image borders instead of cell
  morphology; background fill moves the hot regions back onto the cell for some classes.
- **Probing**: forward hooks + linear probes trained on frozen intermediate activations,
  with a random-weight control and per-class views (multiclass + one-vs-rest), on both the
  SimpleCNN and the fully fine-tuned ResNet-18. Shows where class information becomes
  linearly readable with depth.
- **Per-class evaluation** everywhere: classification reports and confusion matrices.
- **Rigorous protocol**: seed 42, batch size 128, model selection on validation macro-F1,
  test set evaluated exactly once (on the best checkpoint), macro-F1 + balanced accuracy
  (the classes are moderately imbalanced), no leakage — every statistic (background color,
  normalization) is computed on the train split only.

## Repository structure

```
├── notebooks/                            # Jupyter notebooks, in execution order
│   ├── 00-explore_data.ipynb             # dataset exploration, class distribution
│   ├── 01-train_baseline.ipynb           # SimpleCNN from scratch, no augmentation
│   ├── 02a-data_augmentation.ipynb       # augmentation, black fill
│   ├── 02b-data_augmentation.ipynb       # augmentation, estimated-background fill
│   ├── 03a-model_interpretability.ipynb  # saliency + Grad-CAM (black fill)
│   ├── 03b-model_interpretability.ipynb  # saliency + Grad-CAM (background fill)
│   ├── 04-transfer_learning_ResNet18.ipynb  # frozen + layer4/head fine-tuning
│   ├── 05-fine-tuned_all_ResNet18.ipynb     # full fine-tuning, discriminative LRs
│   ├── 06a-probing_SimpleCNN.ipynb       # linear probes on the SimpleCNN
│   ├── 06b-probing_ResNet18.ipynb        # linear probes on the fine-tuned ResNet-18
│   └── 07-conclusion.ipynb               # reloads all best checkpoints, recomputes every metric
├── docs/
│   ├── SimpleCNN_architecture.md         # architecture diagram + parameter breakdown
│   ├── protocol_cnn_baseline.md          # SimpleCNN training/evaluation protocol
│   ├── protocol_finetuning_resnet18.md   # ResNet-18 frozen / partial / full fine-tuning protocol
│   └── results_summary.md                # consolidated results, per-class, Grad-CAM and probing
├── models/SimpleCNN.py                   # the from-scratch CNN
├── src/deep_cnn_bloodmnist/              # data, metrics, evaluation, interpretability, probing, utils
├── train.py                              # training loop: TensorBoard logging + checkpointing
├── outputs/                              # tracked figures and probe tables (CSV/PNG)
├── checkpoints/  runs/  data/            # generated locally, gitignored
├── pyproject.toml, uv.lock               # dependencies managed with uv
└── README.md
```

## Reproduce

```bash
uv sync              # Python 3.12, torch 2.2.2 / torchvision 0.17.2 (see pyproject.toml)
uv run jupyter lab   # open the notebooks in notebooks/ in order, 00 → 07
```

- The dataset downloads automatically on first use into `data/`.
- `data/`, `runs/` and `checkpoints/` are gitignored (generated); `outputs/` is tracked.
- After training, `notebooks/07-conclusion.ipynb` reloads every best checkpoint and
  recomputes the full results table, per-class reports and confusion matrix.
- Training curves: `tensorboard --logdir runs` → http://localhost:6006 (one subfolder per run).

## Limitations and possible next steps

- All ResNet-18 results use 28×28 inputs; a 224×224 variant is untested (the MedMNIST
  benchmark reports stronger 224px results).
- Optional items from the brief not done: a second pretrained network, a
  training-sample-size study (down to 1%), weighted cross-entropy for the imbalanced
  classes, Grad-CAM extended to the ResNet-18.

## Dataset and citation

The dataset is [BloodMNIST](https://medmnist.com/) from the MedMNIST benchmark
(17,092 images of normal blood cells, 8 classes; data file hosted on
[Zenodo](https://zenodo.org/records/10519652), license CC BY 4.0).

If you use this dataset, please cite both MedMNIST papers, as requested on the Zenodo record:

```bibtex
@article{medmnistv2,
    title={MedMNIST v2-A large-scale lightweight benchmark for 2D and 3D biomedical image classification},
    author={Yang, Jiancheng and Shi, Rui and Wei, Donglai and Liu, Zequan and Zhao, Lin and Ke, Bilian and Pfister, Hanspeter and Ni, Bingbing},
    journal={Scientific Data},
    volume={10},
    number={1},
    pages={41},
    year={2023},
    publisher={Nature Publishing Group UK London}
}

@inproceedings{medmnistv1,
    title={MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis},
    author={Yang, Jiancheng and Shi, Rui and Ni, Bingbing},
    booktitle={IEEE 18th International Symposium on Biomedical Imaging (ISBI)},
    pages={191--195},
    year={2021}
}
```

## License

MIT — see [LICENSE](LICENSE).
