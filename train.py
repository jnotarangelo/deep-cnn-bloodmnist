"""Training utilities: device selection, run naming, checkpointing, training loop.

Usage from a notebook (notebooks add the project root to sys.path):

    from deep_cnn_bloodmnist.utils import get_device, save_model, load_checkpoint
    from train import  train

    device = get_device()
    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = train(model, train_loader, val_loader, optimizer, epochs=100,
                    log_dir="../runs", run_name="simpleCNN_augmented",
                    device=device, checkpoint_dir="../checkpoints")
"""


from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from deep_cnn_bloodmnist.metrics import metrics_from_predictions
from deep_cnn_bloodmnist.utils import get_device, make_run_name, save_model, save_checkpoint, load_checkpoint, set_seed


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    log_dir="runs",
    run_name=None,
    device=None,
    eval_every=10,
    checkpoint_dir=None,
    checkpoint_every=20,
    resume_from: str | Path | None = None,
    freeze: bool =False,
    seed: int | None = None,
):
    """Training loop with TensorBoard logging and optional checkpointing.

    - `run_name`: name of the TensorBoard run (directory under `log_dir`). Default:
      `<model.name>_<timestamp>`. The returned history also carries it under "run_name".
    - `device`: torch.device, defaults to `get_device()`. Model and batches are moved to it.
    - `checkpoint_dir`: if set, saves `<run_name>_last.pt` every `checkpoint_every` epochs
      (and at the last epoch), `<run_name>_best.pt` whenever val f1 macro improves, and the
      final weights as `<run_name>.pt` at the end.
    - `resume_from`: path to a checkpoint to resume training from.
    - `seed`: if set, calls `set_seed(seed)` at the start so the run is
      reproducible (dropout, shuffling, etc.). Note: the model weights should
      already be seeded before this call for full reproducibility.

    Returns the history dict with per-epoch metrics: train_loss, train_f1_macro,
    train_bal_acc, plus the "val_*" validation keys (val_epoch, val_loss,
    val_f1_macro, val_bal_acc) and run_name. Metrics are computed once per epoch on the
    concatenated predictions of the whole epoch, shape (N,), not averaged per batch.
    """
    if seed is not None:
        set_seed(seed)
    device = device or get_device()
    model.to(device)
    run_name = make_run_name(model, run_name)
    writer = SummaryWriter(log_dir=str(Path(log_dir) / run_name))
    history = {
        "train_loss": [], "train_f1_macro": [], "train_bal_acc": [],
        "val_epoch": [], "val_loss": [], "val_f1_macro": [], "val_bal_acc": [],
    }

    start_epoch = 0
    best_f1 = 0.0
    if resume_from is not None:
        ckpt = load_checkpoint(resume_from, model, optimizer, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_f1 = ckpt.get("best_f1", max(history["val_f1_macro"], default=0.0))
        print(f"Resumed from {resume_from} (epoch {ckpt['epoch']}, best_f1={best_f1:.4f})")
    for key in ("train_f1_macro", "train_bal_acc", "val_f1_macro", "val_bal_acc"):
        history.setdefault(key, [])

    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    loss = nn.CrossEntropyLoss()

    for epoch in tqdm(range(start_epoch, epochs)):
        # --- Training phase ---
        model.train()
        if freeze:
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
                    m.eval()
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

            val_loss = (cumloss / count).item()
            m = metrics_from_predictions(torch.cat(preds), torch.cat(targets))
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("F1Macro/val", m["f1_macro"], epoch)
            writer.add_scalar("BalancedAccuracy/val", m["balanced_accuracy"], epoch)
            history["val_epoch"].append(epoch)
            history["val_loss"].append(val_loss)
            history["val_f1_macro"].append(m["f1_macro"])
            history["val_bal_acc"].append(m["balanced_accuracy"])

            # Best model so far (validation f1 macro)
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
