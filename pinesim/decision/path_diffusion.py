"""
pinesim/decision/path_diffusion.py
----------------------------------
Version 7, pretraining 2: the DIFFUSION model that draws the path T1 -> pre-grasp [USER: the diffusion policy looks
for the path; it does not choose T2].

  what it draws   the K intermediate points of the path, as lateral offsets (K, 2) from the direct curve
                  (pinesim/decision/tube.py), in units of 4 cm
  what it sees    (a) a picture of the leaves around the direct curve: at S stations along it, a G x G grid across
                      the curve (3 cm cells) filled from the leaf points the CAMERA saw
                  (b) 13 numbers: length of the curve, where the pre-grasp point lies, the approach direction and the
                      jaw axis at both ends - all in the frame of the gripper at T1
  how it learns   DDPM (50 noise steps) on paths the tube planner found with the TRUE leaf geometry of the simulator
                  (pretrain/make_path_dataset.py): from what the camera sees it learns where a path usually stays
                  clear of leaves, including leaves the camera could not see
  how it is used  DDIM (10 steps) draws `path.samples` (16) paths per real-T2 candidate; every one is then judged by
                  the tube rules with the camera's leaf points, exactly like a planner path
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pinesim.decision import tube

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:                       # pragma: no cover
    HAVE_TORCH = False

N_STATIONS, GRID, CELL = 12, 9, 0.03
N_GLOBAL = 13
OFFSET_UNIT = 0.04


def _betas(T: int):
    s = 0.008
    x = np.linspace(0, T, T + 1)
    ac = np.cos(((x / T) + s) / (1 + s) * np.pi * 0.5) ** 2
    ac = ac / ac[0]
    return np.clip(1 - ac[1:] / ac[:-1], 1e-4, 0.999)


# ----------------------------------------------------------------------------- features (numpy, no simulator)
def corridor_features(t1, d1, pre, R0, R1, leaf_pts, k: float = 0.4, d2=None, k2: float = 0.35) -> tuple:
    """(grid (S, G, G) float32, glob (13,) float32) for one candidate. Only camera estimates go in."""
    t1, pre = np.asarray(t1, float), np.asarray(pre, float)
    s = np.linspace(0.0, 1.0, N_STATIONS)
    P, T = tube.base_curve(t1, d1, pre, s, k, d2, k2)
    e1, e2 = tube.lateral_axes(T)
    grid = np.zeros((N_STATIONS, GRID, GRID), np.float32)
    L = float(np.linalg.norm(pre - t1))
    lp = np.asarray(leaf_pts, float).reshape(-1, 3)
    if len(lp):
        rel = lp[:, None, :] - P[None, :, :]                       # (M, S, 3)
        along = np.abs(np.einsum("msk,sk->ms", rel, T))
        j = np.argmin(along + 1e3 * (np.linalg.norm(rel, axis=2) > 0.30), axis=1)
        r = rel[np.arange(len(lp)), j]
        near = np.abs(np.einsum("mk,mk->m", r, T[j])) < max(L / (N_STATIONS - 1), 0.02)
        u = np.einsum("mk,mk->m", r, e1[j])
        v = np.einsum("mk,mk->m", r, e2[j])
        iu = np.floor(u / CELL + GRID / 2.0).astype(int)
        iv = np.floor(v / CELL + GRID / 2.0).astype(int)
        ok = near & (iu >= 0) & (iu < GRID) & (iv >= 0) & (iv < GRID)
        np.add.at(grid, (j[ok], iv[ok], iu[ok]), 1.0)
        grid = np.minimum(grid, 3.0) / 3.0
    F0 = np.column_stack([e1[0], e2[0], T[0]])                      # frame at T1: offsets axes + nose direction
    R0, R1 = np.asarray(R0, float), np.asarray(R1, float)
    glob = np.concatenate([[L / 0.3], F0.T @ ((pre - t1) / max(L, 1e-6)), F0.T @ R1[:, 2], F0.T @ R0[:, 0], F0.T @ R1[:, 0]])
    return grid, glob.astype(np.float32)


def mirror(grid: np.ndarray, glob: np.ndarray, off: np.ndarray | None = None) -> tuple:
    """The same scene seen in a mirror (left <-> right across the path): an equally valid training example."""
    g2 = grid[..., ::-1].copy()
    q = glob.copy()
    q[..., [1, 4]] *= -1.0                                          # chord and approach direction: e1 component flips
    q[..., [8, 9, 11, 12]] *= -1.0                                  # jaw axes (an axis, sign fixed by its e1 component):
                                                                    # mirrored and turned back -> the other two flip
    o2 = None
    if off is not None:
        o2 = off.copy()
        o2[..., 0] *= -1.0
    return g2, q, o2


if HAVE_TORCH:
    class PathEps(nn.Module):
        def __init__(self, K: int = 8, hidden: int = 256, t_dim: int = 32, ctx: int = 128):
            super().__init__()
            self.K, self.t_dim = K, t_dim
            self.conv = nn.Sequential(nn.Conv2d(N_STATIONS, 32, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Flatten(),
                                      nn.Linear(32 * GRID * GRID, ctx), nn.SiLU())
            self.glob = nn.Sequential(nn.Linear(N_GLOBAL, 64), nn.SiLU())
            self.mix = nn.Sequential(nn.Linear(ctx + 64, ctx), nn.SiLU())
            self.net = nn.Sequential(nn.Linear(2 * K + t_dim + ctx, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2 * K))

        def context(self, grid, glob):
            return self.mix(torch.cat([self.conv(grid), self.glob(glob)], dim=1))

        def temb(self, t):
            half = self.t_dim // 2
            f = torch.exp(-np.log(1000.0) * torch.arange(half, dtype=torch.float32) / half)
            a = t.float()[:, None] * f[None, :]
            return torch.cat([torch.sin(a), torch.cos(a)], dim=1)

        def forward(self, x, t, c):
            return self.net(torch.cat([x, self.temb(t), c], dim=1))


class PathDiffusion:
    def __init__(self, K: int = 8, steps: int = 50, sample_steps: int = 10, hidden: int = 256):
        if not HAVE_TORCH:
            raise RuntimeError("PyTorch is needed for the path diffusion model")
        self.K, self.T, self.sample_steps = int(K), int(steps), int(sample_steps)
        self.net = PathEps(self.K, hidden)
        b = _betas(self.T)
        self.ab = torch.tensor(np.cumprod(1 - b), dtype=torch.float32)
        self.meta = {}

    def save(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=self.net.state_dict(), K=self.K, T=self.T, sample_steps=self.sample_steps,
                        hidden=self.net.net[0].out_features, meta=meta or self.meta), path)

    @classmethod
    def load(cls, path):
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(ck["K"], ck["T"], ck["sample_steps"], ck.get("hidden", 256))
        obj.net.load_state_dict(ck["state"])
        obj.net.eval()
        obj.meta = ck.get("meta", {})
        return obj

    def loss(self, x0, grid, glob):
        """Noise-prediction loss; x0 (B, 2K) in OFFSET_UNIT."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,))
        eps = torch.randn_like(x0)
        ab = self.ab[t][:, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return ((self.net(xt, t, self.net.context(grid, glob)) - eps) ** 2).mean()

    def sample(self, grid: np.ndarray, glob: np.ndarray, n: int = 16, seed: int = 0) -> np.ndarray:
        """n offset sets (n, K, 2) in metres for one candidate (DDIM, deterministic steps, random start)."""
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            c = self.net.context(torch.from_numpy(grid[None]).float(), torch.from_numpy(glob[None]).float()).repeat(n, 1)
            x = torch.randn((n, 2 * self.K), generator=g)
            ts = np.linspace(self.T - 1, 0, self.sample_steps).round().astype(int)
            for i, t in enumerate(ts):
                ab_t = self.ab[t]
                eps = self.net(x, torch.full((n,), int(t)), c)
                x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-3.0, 3.0)
                if i + 1 < len(ts):
                    ab_n = self.ab[ts[i + 1]]
                    x = ab_n.sqrt() * x0 + (1 - ab_n).sqrt() * eps
                else:
                    x = x0
        return x.numpy().reshape(n, self.K, 2) * OFFSET_UNIT


class DiffusionSampler:
    """Path proposals from the diffusion model (the interface of pinesim/decision/pathgen.py)."""
    name = "diffusion"

    def __init__(self, cfg: dict, model_file):
        self.cfg = cfg
        self.model = PathDiffusion.load(model_file)
        K = tube.tube_params(cfg)["n_mid"]
        if self.model.K != K:
            raise ValueError(f"path model has {self.model.K} intermediate points, tube.n_mid is {K}")
        self.calls = 0

    def propose(self, t1, d1, pre, R0, R1, leaf_pts, leaf_rad, base_dist=None, seen=None, rng=None, k: int = 16, d2=None) -> list:
        p = tube.tube_params(self.cfg)
        grid, glob = corridor_features(t1, d1, pre, R0, R1, leaf_pts, p["start_tangent"], d2, p["end_tangent"])
        seed = int(rng.integers(1 << 30)) if rng is not None else self.calls
        self.calls += 1
        offs = self.model.sample(grid, glob, n=int(k), seed=seed)
        offs = np.clip(offs, -p["max_offset"], p["max_offset"])
        out = [o for o in offs]
        if bool(self.cfg.get("path", {}).get("include_direct", False)):
            out.append(np.zeros((self.model.K, 2)))
        return out
