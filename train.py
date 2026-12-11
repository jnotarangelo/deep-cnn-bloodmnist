"""Training utilities: device selection, run naming, checkpointing, training loop.

Usage from a notebook (notebooks add the project root to sys.path):

    from train import get_device, train, save_model, load_checkpoint

    device = get_device()
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = train(model, train_loader, val_loader, optimizer, epochs=100,
                    log_dir="../runs", run_name="simpleCNN_augmented",
                    device=device, checkpoint_dir="../checkpoints")
"""

from datetime import datetime
from pathlib import Path

import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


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
    best_acc: float,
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
            "best_acc": best_acc,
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


def accuracy(output, target):
    """Accuracy from raw logits. Kept for the notebooks' final test evaluation."""
    target = target.view(-1)
    return (output.argmax(dim=1) == target).float().mean()


def compute_metrics(output, target) -> dict:
    """Metrics from raw logits.

    output: (N, C) logits — dim 0 = samples of the batch, dim 1 = classes.
    target: (N,) class indices (view(-1) flattens e.g. (N, 1) -> (N,)).
    """
    return metrics_from_predictions(output.argmax(dim=1), target)


def metrics_from_predictions(pred, target) -> dict:
    """Accuracy, macro-F1 and balanced accuracy from predictions pred (N,) and labels target (N,).

    Both vectors are 1-D of length N (one class index per sample), so every metric
    reduces along the only dimension, dim 0. Macro-F1 averages the per-class F1 over
    the C classes with equal weight; balanced accuracy is the mean of the per-class
    recalls. Computed on the whole epoch at once, not averaged per batch (F1 is a
    ratio of counts, so averaging batch F1s would not give the global F1).
    """
    target = target.view(-1)
    y_true = target.cpu().numpy()
    y_pred = pred.cpu().numpy()
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    log_dir="runs",
    run_name=None,
    device=None,
    eval_every=5,
    checkpoint_dir=None,
    checkpoint_every=10,
    resume_from=None,
):
    """Training loop with TensorBoard logging and optional checkpointing.

    - `run_name`: name of the TensorBoard run (directory under `log_dir`). Default:
      `<model.name>_<timestamp>`. The returned history also carries it under "run_name".
    - `device`: torch.device, defaults to `get_device()`. Model and batches are moved to it.
    - `checkpoint_dir`: if set, saves `<run_name>_last.pt` every `checkpoint_every` epochs
      (and at the last epoch), `<run_name>_best.pt` whenever val accuracy improves, and the
      final weights as `<run_name>.pt` at the end.
    - `resume_from`: path to a checkpoint to resume training from.

    Returns the history dict with per-epoch metrics: train_loss, train_acc, train_f1_macro,
    train_bal_acc, plus the "test_*" validation keys (test_epoch, test_loss, test_acc,
    test_f1_macro, test_bal_acc) and run_name. Metrics are computed once per epoch on the
    concatenated predictions of the whole epoch, shape (N,), not averaged per batch.
    """
    device = device or get_device()
    model.to(device)
    run_name = make_run_name(model, run_name)
    writer = SummaryWriter(log_dir=str(Path(log_dir) / run_name))
    history = {
        "train_loss": [], "train_f1_macro": [], "train_bal_acc": [],
        "test_epoch": [], "test_loss": [], "test_f1_macro": [], "test_bal_acc": [],
    }

    start_epoch = 0
    best_f1 = 0.0
    if resume_from is not None:
        ckpt = load_checkpoint(resume_from, model, optimizer, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_f1 = ckpt.get("best_f1", max(history["test_f1_macro"], default=0.0))
        print(f"Resumed from {resume_from} (epoch {ckpt['epoch']}, best_f1={best_f1:.4f})")
    for key in ("train_f1_macro", "train_bal_acc", "test_f1_macro", "test_bal_acc"):
        history.setdefault(key, [])

    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    loss = nn.CrossEntropyLoss()

    for epoch in tqdm(range(start_epoch, epochs)):
        # --- Training phase ---
        model.train()
        cumloss, count = 0, 0
        preds, targets = [], []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            l = loss(output, y)
            l.backward()
            optimizer.step()
            cumloss += l * len(x)
            preds.append(output.argmax(dim=1))
            targets.append(y)
            count += len(x)

        train_loss = (cumloss / count).item()
        m = metrics_from_predictions(torch.cat(preds), torch.cat(targets))
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("F1Macro/train", m["f1_macro"], epoch)
        writer.add_scalar("BalancedAccuracy/train", m["balanced_accuracy"], epoch)
        history["train_loss"].append(train_loss)
        history["train_f1_macro"].append(m["f1_macro"])
        history["train_bal_acc"].append(m["balanced_accuracy"])

        # --- Periodic evaluation on the validation set ---
        if epoch % eval_every == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                cumloss, count = 0, 0
                preds, targets = [], []
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    output = model(x)
                    l = loss(output, y)
                    cumloss += l * len(x)
                    preds.append(output.argmax(dim=1))
                    targets.append(y)
                    count += len(x)

            test_loss = (cumloss / count).item()
            m = metrics_from_predictions(torch.cat(preds), torch.cat(targets))
            writer.add_scalar("Loss/test", test_loss, epoch)
            writer.add_scalar("F1Macro/test", m["f1_macro"], epoch)
            writer.add_scalar("BalancedAccuracy/test", m["balanced_accuracy"], epoch)
            history["test_epoch"].append(epoch)
            history["test_loss"].append(test_loss)
            history["test_f1_macro"].append(m["f1_macro"])
            history["test_bal_acc"].append(m["balanced_accuracy"])

            # Best model so far (validation accuracy)
            if checkpoint_dir is not None and m["f1_macro"] > best_f1:
                best_f1 = m["f1_macro"]
                save_checkpoint(Path(checkpoint_dir) / f"{run_name}_best.pt", model, optimizer, epoch, history, run_name, best_f1)

        # --- Periodic checkpoint (latest state, used to resume) ---
        if checkpoint_dir is not None and (epoch % checkpoint_every == 0 or epoch == epochs - 1):
            save_checkpoint(Path(checkpoint_dir) / f"{run_name}_last.pt", model, optimizer, epoch, history, run_name, best_f1)

    writer.close()
    history["run_name"] = run_name

    # Final weights only (small file)
    if checkpoint_dir is not None:
        save_model(model, Path(checkpoint_dir) / f"{run_name}.pt")

    return history
