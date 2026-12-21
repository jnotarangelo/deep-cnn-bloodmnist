# SimpleCNN — architecture

This document describes **only the architecture** of `SimpleCNN` (`models/SimpleCNN.py`), a CNN defined from scratch for BloodMNIST (3×28×28 inputs, 8 classes). The training and evaluation protocol is documented separately in `docs/protocol_cnn_baseline.md`.

## Architecture of the `SimpleCNN` network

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

### Design choices

- Convolution weights initialized with **Xavier uniform** (`xavier_uniform_`).
- The network is split into two explicit blocks: `feature` (feature extractor: `conv1` → `conv3`) and `classifier` (fully connected head: `lin1` → `lin4`) — handy for probing later (hooks on `feature`).


