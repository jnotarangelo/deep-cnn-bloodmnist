import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

def accuracy(output, target):
    return (torch.argmax(output, dim=1).view(target.size(0),)-1 == target.view(-1,1)).float().mean()


def train(model, train_loader, test_loader, optimizer, epochs, log_dir="runs"):
    loss = nn.CrossEntropyLoss()
    writer = SummaryWriter(log_dir=log_dir + f"/{model.name}")

    for epoch in tqdm(range(epochs)):
        # --- Phase d'entraînement ---
        model.train()
        cumloss, cumacc, count = 0, 0, 0
        for x, y in train_loader:
            optimizer.zero_grad()
            output = model(x)
            l = loss(output, y)
            l.backward()
            optimizer.step()
            cumloss += l * len(x)
            cumacc += accuracy(output, y) * len(x)
            count += len(x)

        train_loss = (cumloss / count).item()
        train_acc = (cumacc / count).item()
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)

        # --- Évaluation périodique ---
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                cumloss, cumacc, count = 0, 0, 0
                for x, y in test_loader:
                    output = model(x)
                    l = loss(output, y)
                    cumloss += l * len(x)
                    cumacc += accuracy(output, y) * len(x)
                    count += len(x)

            test_loss = (cumloss / count).item()
            test_acc = (cumacc / count).item()
            writer.add_scalar("Loss/test", test_loss, epoch)
            writer.add_scalar("Accuracy/test", test_acc, epoch)

    writer.close()
