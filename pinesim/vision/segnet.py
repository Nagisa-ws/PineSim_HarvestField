"""
pinesim/vision/segnet.py
------------------------
Version 7 computer vision (pretraining 1): a small U-Net that labels every pixel of the gripper-camera image as
background / leaf / fruit / crown. It replaces the colour thresholds of version 6 inside `Perceiver.masks()`;
everything after the masks (3D points, one cluster per pineapple, shape fit, nearest fruit first) is unchanged, so
the pixels give the recognition of every pineapple in view and the depth gives which one is nearest [USER].

    net = SegModel.load("models/seg_unet.pt")
    fruit_mask, leaf_mask, crown_mask = net.masks(rgb)          # rgb: (H, W, 3) uint8, masks at the image size

About 0.12 M parameters; one 640 x 480 image takes a few tens of milliseconds on a CPU core (the image is halved
for the network and the class scores are scaled back up).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:                       # pragma: no cover
    HAVE_TORCH = False

N_CLASSES = 4
MEAN = np.array([0.40, 0.42, 0.25], np.float32)
STD = np.array([0.25, 0.22, 0.20], np.float32)

if HAVE_TORCH:
    def _block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self, width: int = 16, n_classes: int = N_CLASSES):
            super().__init__()
            w = width
            self.e1, self.e2, self.e3 = _block(3, w), _block(w, 2 * w), _block(2 * w, 4 * w)
            self.d2, self.d1 = _block(4 * w + 2 * w, 2 * w), _block(2 * w + w, w)
            self.head = nn.Conv2d(w, n_classes, 1)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(F.max_pool2d(a, 2))
            c = self.e3(F.max_pool2d(b, 2))
            y = self.d2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
            y = self.d1(torch.cat([F.interpolate(y, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
            return self.head(y)


class SegModel:
    def __init__(self, width: int = 16, size=(320, 240)):
        if not HAVE_TORCH:
            raise RuntimeError("PyTorch is needed for the segmentation model")
        self.net = UNet(width)
        self.width, self.size = int(width), (int(size[0]), int(size[1]))
        self.meta = {}

    # ------------------------------------------------------------------ files
    def save(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=self.net.state_dict(), width=self.width, size=self.size, meta=meta or self.meta), path)

    @classmethod
    def load(cls, path):
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(int(ck.get("width", 16)), tuple(ck.get("size", (320, 240))))
        obj.net.load_state_dict(ck["state"])
        obj.net.eval()
        obj.meta = ck.get("meta", {})
        return obj

    # ------------------------------------------------------------------ inference
    @staticmethod
    def prepare(rgb_small: np.ndarray) -> "torch.Tensor":
        """(N, h, w, 3) uint8 -> normalised float tensor (N, 3, h, w)."""
        x = (rgb_small.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))

    def scores(self, rgb: np.ndarray) -> np.ndarray:
        """Class scores (4, H, W) at the size of `rgb`."""
        import cv2
        H, W = rgb.shape[:2]
        small = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA) if (W, H) != self.size else rgb
        with torch.no_grad():
            lg = self.net(self.prepare(small[None]))
            if (W, H) != self.size:
                lg = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
        return lg[0].numpy()

    def classes(self, rgb: np.ndarray) -> np.ndarray:
        return np.argmax(self.scores(rgb), axis=0).astype(np.uint8)

    def masks(self, rgb: np.ndarray):
        """(fruit, leaf, crown) boolean masks; `leaf` excludes the crown."""
        c = self.classes(rgb)
        return c == 2, c == 1, c == 3


def load_seg_model(cfg: dict, log=print):
    """The model of `perception.model` (None when it is not configured, missing or broken: colour thresholds are
    used then, and the reason is printed once)."""
    p = cfg.get("perception", {})
    f = p.get("model")
    if not f or str(p.get("masks", "model")) == "hsv":
        return None
    modes = p.get("model_modes")                 # the model saw the realistic scene only; other scenes use colours
    if modes and str(cfg.get("task", {}).get("mode")) not in [str(m) for m in modes]:
        return None
    from pinesim.config import PROJECT_ROOT
    f = Path(f)
    f = f if f.is_absolute() else PROJECT_ROOT / f
    if not f.exists():
        log(f"[vision] segmentation model {f} not found: colour thresholds used instead")
        return None
    try:
        return SegModel.load(f)
    except Exception as e:
        log(f"[vision] segmentation model {f} could not be loaded ({e}): colour thresholds used instead")
        return None
