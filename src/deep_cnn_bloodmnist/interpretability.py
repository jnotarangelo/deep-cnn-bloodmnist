import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from deep_cnn_bloodmnist.utils import get_device

def get_saliency(model, image, label, ax=None):
    device = get_device()
    model.zero_grad()
    model.to(device)

    image = image.unsqueeze(0)
    image = image.to(device)
    image = image.requires_grad_(True)

    with torch.enable_grad():
        outputs = F.softmax(model(image), dim=1)
        outputs[0, label].backward()

    saliency = image.grad.abs()
    saliency = saliency.squeeze(0).max(dim=0).values

    img_np = image.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()

    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(8, 8))
        ax[0].imshow(img_np)
        ax[0].set_title(f"Original image - label = {label}")
        ax[1].imshow(saliency.cpu(), cmap="seismic", interpolation="bilinear")
        ax[1].set_title(f"Saliency - label = {label}")
        plt.show()

    return img_np, saliency.cpu()
