"""
pinesim/vision/seg_labels.py
----------------------------
Per-pixel class labels from the simulator's segmentation render (TRAINING LABELS and metrics only - the robot never
reads them at run time).

Classes:  0 background (soil, beds, vehicle, robot, sky)   1 leaf (leaves, plant stem, stalk under the fruit)
          2 fruit                                          3 crown
"""
from __future__ import annotations

import mujoco
import numpy as np

BACKGROUND, LEAF, FRUIT, CROWN = 0, 1, 2, 3
CLASS_NAMES = ["background", "leaf", "fruit", "crown"]


def geom_classes(m: mujoco.MjModel) -> np.ndarray:
    """Class of every geom, from its name / material (generated scenes of pinesim/model/builder*.py)."""
    out = np.zeros(m.ngeom + 1, np.uint8)                       # last entry: "no geom" (id -1)
    mat_name = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, int(m.geom_matid[g])) or "") \
        if m.geom_matid[g] >= 0 else ""
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        mt = mat_name(g)
        c = BACKGROUND
        if "crown" in n or "tuft" in n or mt == "crown":
            c = CROWN
        elif n.endswith("_fruit_vis") or (n.startswith("fruit") and n.endswith(("_vis", "_body"))) or \
                ("_fill_" in n and n.endswith("_vis")) or mt == "fruit":
            c = FRUIT
        elif "_neck" in n:
            c = CROWN
        elif "_leaves_" in n or "stemvis" in n or "peduncle" in n or n.startswith("stalk") or mt in ("leaf", "leaf_orange", "stalk"):
            c = LEAF
        elif (b.startswith("p") and "ros" in b) or (b.startswith("p") and "blk" in b):
            c = LEAF                                            # leaf segments of the interactive plants
        out[g] = c
    return out


def label_image(seg: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Segmentation image of geom ids (-1 = nothing) -> class image (uint8)."""
    return classes[np.where(seg < 0, len(classes) - 1, seg)]
