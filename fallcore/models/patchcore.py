"""PatchCore scoring with the four memory banks (BUILD_PLAN 2.4)."""
import csv

import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T

from config import models as M

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(M.IMAGENET_MEAN, M.IMAGENET_STD)])


def load_summary(path=M.SUMMARY_CSV):
    with open(path) as f:
        return {r["activity"]: {"threshold": float(r["threshold"]), "calib_min": float(r["calib_score_min"]),
                                "calib_max": float(r["calib_score_max"]),
                                "specificity": float(r["final_specificity"]), "roc_auc": float(r["roc_auc"])}
                for r in csv.DictReader(f)}


class PatchCore:
    def __init__(self, device="cpu"):
        self.device = device
        w = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        self.net = torchvision.models.wide_resnet50_2(weights=w).eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self._feats = {}
        self.net.layer2.register_forward_hook(lambda m, i, o: self._feats.__setitem__("l2", o))
        self.net.layer3.register_forward_hook(lambda m, i, o: self._feats.__setitem__("l3", o))
        self.pool = torch.nn.AvgPool2d(3, stride=1, padding=1)
        self.banks = {}
        for b in M.BANKS:
            t = torch.load(M.BANK_DIR / f"memory_bank_{b}.pt", map_location="cpu", weights_only=True)
            assert t.ndim == 2 and t.shape[1] == 1536, (b, t.shape)
            self.banks[b] = t.to(device)
        self.cfg = load_summary()

    @torch.no_grad()
    def patches(self, images):
        """list of PIL 456x456 -> (N, 784, 1536)."""
        x = torch.stack([_tf(im) for im in images]).to(self.device)
        self._feats.clear()
        self.net(x)
        l2, l3 = self.pool(self._feats["l2"]), self.pool(self._feats["l3"])
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], dim=1)
        return f.flatten(2).transpose(1, 2)

    @torch.no_grad()
    def score_maps(self, images):
        """-> {bank: (N, 28, 28) per-patch min distance to the bank}. Image score = max over patches."""
        p = self.patches(images)
        return {b: torch.stack([torch.cdist(pi, bank).min(dim=1).values for pi in p]).reshape(-1, 28, 28).cpu()
                for b, bank in self.banks.items()}

    @torch.no_grad()
    def score(self, images):
        """-> {bank: tensor (N,) image anomaly scores} (max over patches of min distance to the bank)."""
        return {b: m.flatten(1).max(dim=1).values for b, m in self.score_maps(images).items()}


def peak_quadrant(m):
    """Where the largest patch distance of a 28x28 map lies (split at 114 px of the 224 image, as in the heatmap notebook)."""
    r, c = divmod(int(m.flatten().argmax()), 28)
    y, x = (r + 0.5) * 8, (c + 0.5) * 8
    return ("Acc1" if y < 114 else "Gyro") + "-" + ("Scalogram" if x < 114 else "Kurtogram")
