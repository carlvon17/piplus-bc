"""Supervised dual-encoder actor and visual-only inference controller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from supervisualmimic.models import DepthEncoder, MultiEncoderAE
from torch import nn

from piplus_bc.onboard.model import Motors


@dataclass
class Config:
    seed: int = 261227
    device: str = "cuda:0"
    dt: float = 0.005
    n: int = 1024
    hidden: tuple = (2048, 1024, 512, 256)
    dynamics: tuple = (2048, 2048, 2048)
    critic: tuple = (256, 128)
    imag_batch: int = 1024
    wm_batch: int = 512
    wm_batches: int = 10
    window: int = 8
    history: int = 10
    replay_size: int = 1000
    replay_ratio: float = 16
    latent: int = 32
    lr: float = 2e-4
    wm_lr: float = 2e-4
    horizon: int = 8
    capture: bool = True
    noise: bool = True
    max_lag: int = 0

    def __post_init__(self):
        if (
            any(n % 2 for n in (self.n, self.imag_batch))
            or min(self.n, self.imag_batch, self.wm_batch) < 2
        ):
            raise ValueError("Need equally sized slots and nonempty batches")
        if (
            self.window < 2
            or self.max_lag < 0
            or self.max_lag > 4
            or self.history != 10
        ):
            raise ValueError("Bad window, lag or history")
        if self.horizon * self.imag_batch % 4:
            raise ValueError("Critic requires balanced minibatches")

    @classmethod
    def cpu(cls):
        return cls(
            device="cpu",
            dt=0.001,
            n=8,
            hidden=(128, 96, 64),
            dynamics=(192, 192, 192),
            critic=(96, 64),
            imag_batch=8,
            wm_batch=16,
            wm_batches=2,
            replay_size=128,
            capture=False,
        )

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Task:
    name: str
    goal_dim: int
    normalize_goal: bool
    build_encoder: Callable | None = None


class PiVision(DepthEncoder):
    """Reuse SVM's depth CNN and history head for a registered 2-channel grid."""

    def __init__(self, obs_dim, history_length, hidden_dims, latent_dim):
        super().__init__(
            (40, 30), 15, obs_dim, history_length, hidden_dims, latent_dim, 128
        )
        self.cnn[0] = nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=2)
        self._num_pixels = 2400

    def embed(self, goal):
        grid = goal[:, :2400].reshape(-1, 2, 40, 30)
        feature = F.elu(self.project(self.cnn(grid)))
        return torch.cat([feature, goal[:, 2400:]], 1)


def make_actor(cfg):
    specs = [Task("motion", 530, True), Task("vision", 2415, False, PiVision)]
    model = MultiEncoderAE(
        72,
        22,
        specs,
        {"motion": 0.5, "vision": 0.5},
        cfg.latent,
        tuple(cfg.hidden),
        # Both encoders learn through the shared decoder from action labels alone.
        latent_bc_weight=0.0,
        history_length=cfg.history,
    )
    # Start close to the factory pose. No tanh or clamp before the motor mapping.
    with torch.no_grad():
        model.decoder[-1].weight.mul_(0.025)
        model.decoder[-1].bias.zero_()
    return model.to(cfg.device)


class VisualController(nn.Module):
    """The entire deployable network, with no reference or scene input."""

    def __init__(self, actor):
        super().__init__()
        self.normalizer = actor.obs_normalizer
        self.vision = actor.encoders["vision"]
        self.decoder = actor.decoder
        self.motors = Motors().to(next(actor.parameters()).device)

    def forward(self, history, grid, lines, goal):
        h = self.normalizer(history)
        visual = torch.cat([grid.flatten(1), lines.flatten(1), goal], 1)
        z = torch.tanh(self.vision(visual, h))
        raw = self.decoder(torch.cat([z, h.flatten(1)], dim=-1))
        return self.motors(raw)
