"""Load the original supervised checkpoint and validate its input conventions."""

import os

import torch

from piplus_bc.onboard.model import motor_spec

from .learning import Config, make_actor
from .reference import DATA, digest, model_id


def validate_bundle(b):
    if b.get("model") != model_id() or b.get("motors") != motor_spec():
        raise ValueError("Cannot change actuator conventions or robot model")
    if b.get("dataset") != digest(DATA / "manifest.json"):
        raise ValueError("Motion bank changed")


def actor_from(path, device="cpu"):
    b = torch.load(path, map_location="cpu", weights_only=True)
    validate_bundle(b)
    config = dict(b["config"])
    # Older checkpoints stored the latent loss weight. It has no model parameters.
    config.pop("align", None)
    cfg = Config(**config)
    cfg.device = device
    actor = make_actor(cfg)
    actor.load_state_dict(b["actor"], strict=True)
    return actor.eval(), cfg, b["step"]


def save_atomic(bundle, path):
    tmp = path.with_suffix(".partial")
    torch.save(bundle, tmp)
    os.replace(tmp, path)
