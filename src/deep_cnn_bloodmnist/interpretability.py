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

def get_cam(model, image, label=None, ax=None):
    """Grad-CAM on the last conv layer (model.feature[-1]).
    image: (C,H,W) tensor. Returns (img_np (H,W,C), cam (H,W) in [0,1])."""
    device = get_device()
    model.to(device).eval()
    image = image.unsqueeze(0).to(device)              # (1,3,28,28)

    acts, grads = {}, {}
    h1 = model.feature[-1].register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = model.feature[-1].register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    model.zero_grad()
    with torch.enable_grad():
        out = F.softmax(model(image), dim=1)
        if label is None:
            label = out.argmax(dim=1).item()
        out[0, label].backward()
    h1.remove(); h2.remove()

    A, G = acts["v"], grads["v"]                       # (1,32,5,5)
    w = G.mean(dim=(2, 3), keepdim=True)                # weight Grad-CAM (1,32,1,1)
    cam = F.relu((w * A).sum(1, keepdim=True)).detach()  # (1,1,5,5)
    cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False).squeeze()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)   # (28,28) in [0,1]

    img_np = image.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        plot_cam_row(ax, img_np, cam.cpu(), label)
        plt.show()
    return img_np, cam.cpu()