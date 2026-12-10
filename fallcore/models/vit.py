"""ViT-B/16 activity classifier (BUILD_PLAN 2.3)."""
from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T

from config import models as M

_tf = T.Compose([T.Resize((384, 384)), T.ToTensor(), T.Normalize(M.IMAGENET_MEAN, M.IMAGENET_STD)])


def load_vit(path=M.VIT_CKPT, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)  # owner's own trusted checkpoint
    assert ck["classes"] == M.CLASSES, "class order differs from BUILD_PLAN 2.3"
    model = torchvision.models.vit_b_16(weights=None, image_size=384)
    model.heads = nn.Sequential(OrderedDict(dropout=nn.Dropout(0.2), head=nn.Linear(768, len(M.CLASSES))))
    sd = {k.removeprefix("module."): v for k, v in ck["model"].items() if k != "n_averaged"}
    model.load_state_dict(sd)
    return model.eval().to(device)


@torch.no_grad()
def predict(model, images, device="cpu"):
    """images: list of PIL 384x384 -> (N, 15) softmax probabilities."""
    x = torch.stack([_tf(im) for im in images]).to(device)
    return torch.softmax(model(x), dim=1).cpu()


def region_shares(cam):
    """cam: (384, 384) map -> share of its mass per mosaic region (cell 188, gutter 8)."""
    tot = float(cam.sum()) or 1.0
    rows, cols = {"Acc1": slice(0, 188), "Gyro": slice(196, 384)}, {"Scalogram": slice(0, 188), "Spectrogram": slice(196, 384)}
    out = {f"{r}-{c}": float(cam[rs, cs].sum()) / tot for r, rs in rows.items() for c, cs in cols.items()}
    out["gutters"] = max(0.0, 1.0 - sum(out.values()))
    return out


def gradcam(model, image, class_idx=None, device="cpu"):
    """Grad-CAM (BUILD_PLAN 2.3): hook encoder.layers[-1].ln_1, drop the class token, weights = gradient averaged
    over the 576 tokens, ReLU of the weighted sum, 24x24 -> bilinear 384, divided by max.
    Returns (24x24 map, class index, region shares)."""
    store = {}
    layer = model.encoder.layers[-1].ln_1

    def fwd(_m, _i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            model.zero_grad()
            logits = model(_tf(image).unsqueeze(0).to(device))
            k = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, k].backward()
    finally:
        h.remove()
    a, g = store["a"][0, 1:], store["g"][0, 1:]            # (576, 768)
    cam = torch.relu((a * g.mean(0)).sum(1)).reshape(24, 24).detach()
    up = torch.nn.functional.interpolate(cam[None, None], size=(384, 384), mode="bilinear", align_corners=False)[0, 0]
    up = up / up.max().clamp_min(1e-12)
    small = (cam / cam.max().clamp_min(1e-12))
    return small.cpu(), k, region_shares(up.cpu())
