"""Pretraining 1 (computer vision), step 2: train the pixel classifier and compare it with the colour thresholds.

    python pretrain/train_seg.py --train outputs/pretrain/seg/train.npz --val outputs/pretrain/seg/val.npz \
        --epochs 12 --out models/seg_unet.pt

Writes the model, `outputs/pretrain/seg/metrics.json` (IoU per class for the network and for the version 6 colour
thresholds on the same validation images) and `outputs/pretrain/seg/examples.png`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from pinesim.config import load_config
from pinesim.vision.segnet import N_CLASSES, SegModel
from pinesim.vision.seg_labels import CLASS_NAMES


def iou(pred: np.ndarray, lab: np.ndarray, k: int) -> float:
    a, b = pred == k, lab == k
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def hsv_classes(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    """Version 6 colour thresholds as a class image (leaf and crown are one colour class there -> both 'leaf')."""
    from pinesim.vision.perception import Perceiver
    fruit, leaf = Perceiver(dict(cfg, perception=dict(cfg["perception"], masks="hsv"))).masks(rgb)
    out = np.zeros(rgb.shape[:2], np.uint8)
    out[leaf] = 1
    out[fruit] = 2
    return out


def augment(x: np.ndarray, y: np.ndarray, rng) -> tuple:
    """Flips (the gripper works in both rolls), brightness / contrast / colour-balance jitter, sensor noise."""
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x.astype(np.float32)
    x = x * rng.uniform(0.75, 1.25, size=(len(x), 1, 1, 1)) + rng.uniform(-12, 12, size=(len(x), 1, 1, 1))
    x = x * rng.uniform(0.93, 1.07, size=(len(x), 1, 1, 3))
    x = x + rng.normal(0, 4.0, size=x.shape)
    return np.clip(x, 0, 255).astype(np.uint8), np.ascontiguousarray(y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="outputs/pretrain/seg/train.npz")
    ap.add_argument("--val", default="outputs/pretrain/seg/val.npz")
    ap.add_argument("--out", default="models/seg_unet.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--crop", type=int, nargs=2, default=[160, 128], metavar=("W", "H"),
                    help="training on random crops of this size (the network is fully convolutional; it runs on the "
                         "whole image afterwards). 0 0 = whole images (4x slower on a CPU)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr, va = np.load(a.train), np.load(a.val)
    Xt, Yt, Xv, Yv = tr["rgb"], tr["lab"], va["rgb"], va["lab"]
    size = (Xt.shape[2], Xt.shape[1])
    model = SegModel(a.width, size)
    net = model.net
    n_par = sum(p.numel() for p in net.parameters())
    share = np.array([(Yt == k).mean() for k in range(N_CLASSES)])
    wts = torch.tensor(np.clip(1.0 / np.sqrt(share / share.max() + 1e-6), 1.0, 4.0), dtype=torch.float32)
    print(f"train {len(Xt)} / val {len(Xv)} images {size}, {n_par} parameters, class share {np.round(share, 3)}, "
          f"class weights {np.round(wts.numpy(), 2)}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(Xt) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    out_dir = Path("outputs/pretrain/seg")
    out_dir.mkdir(parents=True, exist_ok=True)
    hist, t0 = [], time.time()

    def evaluate():
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xv), 32):
                preds.append(net(model.prepare(Xv[i:i + 32])).argmax(1).numpy().astype(np.uint8))
        net.train()
        P = np.concatenate(preds)
        return P, [iou(P, Yv, k) for k in range(N_CLASSES)]

    for ep in range(a.epochs):
        order = rng.permutation(len(Xt))
        tot, nb = 0.0, 0
        for i in range(0, len(order), a.batch):
            idx = np.sort(order[i:i + a.batch])
            xb, yb = Xt[idx], Yt[idx]
            if a.crop[0] > 0:
                cw, ch = a.crop
                u0 = int(rng.integers(0, xb.shape[2] - cw + 1))
                v0 = int(rng.integers(0, xb.shape[1] - ch + 1))
                xb, yb = xb[:, v0:v0 + ch, u0:u0 + cw], yb[:, v0:v0 + ch, u0:u0 + cw]
            xb, yb = augment(xb, yb, rng)
            loss = F.cross_entropy(net(model.prepare(xb)), torch.from_numpy(yb.astype(np.int64)), weight=wts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        _, ious = evaluate()
        hist.append(dict(epoch=ep + 1, loss=tot / nb, iou=ious, wall_s=round(time.time() - t0, 1)))
        print(f"epoch {ep + 1:2d}/{a.epochs}  loss {tot / nb:.4f}  val IoU " +
              "  ".join(f"{n} {v:.3f}" for n, v in zip(CLASS_NAMES, ious)) + f"  ({time.time() - t0:.0f} s)", flush=True)
    P, ious = evaluate()
    cfg = load_config("harvest")
    Ph = np.array([hsv_classes(x, cfg) for x in Xv])
    Yh = np.where(Yv == 3, 1, Yv)                         # the colour thresholds cannot tell crown from leaf
    Pm = np.where(P == 3, 1, P)
    metrics = dict(parameters=int(n_par), image_size=list(size), train_images=int(len(Xt)), val_images=int(len(Xv)),
                   epochs=a.epochs, wall_s=round(time.time() - t0, 1),
                   network_iou={n: v for n, v in zip(CLASS_NAMES, ious)},
                   network_iou_leaf_and_crown_as_one={"background": iou(Pm, Yh, 0), "leaf+crown": iou(Pm, Yh, 1), "fruit": iou(Pm, Yh, 2)},
                   colour_threshold_iou={"background": iou(Ph, Yh, 0), "leaf+crown": iou(Ph, Yh, 1), "fruit": iou(Ph, Yh, 2)},
                   pixel_accuracy_network=float((P == Yv).mean()), pixel_accuracy_colour=float((Ph == Yh).mean()),
                   history=hist)
    model.save(a.out, meta=dict(metrics={k: v for k, v in metrics.items() if k != "history"}, classes=CLASS_NAMES))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    try:
        import cv2
        pal = np.array([[60, 50, 40], [40, 160, 40], [240, 210, 40], [200, 60, 200]], np.uint8)
        rows = [np.hstack([Xv[i], pal[Yv[i]], pal[P[i]], pal[Ph[i]]]) for i in range(min(4, len(Xv)))]
        cv2.imwrite(str(out_dir / "examples.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    except Exception as e:
        print("examples.png not written:", e)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
