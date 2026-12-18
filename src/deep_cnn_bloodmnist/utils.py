import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn


def set_seed(seed: int = 42) -> None:
    """Fix all random number generators for reproducible experiments.

    Seeds Python's `random`, NumPy and PyTorch (CPU and all CUDA devices).
    On CUDA, also enables deterministic cuDNN algorithms (slower but
    bit-for-bit reproducible). Note: MPS (Apple Silicon) does not guarantee
    bit-for-bit reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Best available device: CUDA if present, else MPS (Apple Silicon), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_run_name(model: nn.Module, run_name: str | None = None) -> str:
    """Default run name: <model.name>_<timestamp>, easy to spot in TensorBoard."""
    if run_name is None:
        run_name = f"{model.name}_{datetime.now():%Y%m%d-%H%M%S}"
    return run_name


def save_model(model: nn.Module, path: str | Path) -> None:
    """Save only the weights (state_dict): small file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    run_name: str,
    best_f1: float,
) -> None:
    """Save a full training checkpoint (weights + optimizer + epoch + history) to resume later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "run_name": run_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_f1": best_f1,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load a checkpoint; restores model/optimizer if provided, returns the full dict."""
    ckpt = torch.load(path, map_location=map_location)
    if model is not None:
        model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt
