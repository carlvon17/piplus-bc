"""Regression checks for action supervision and the original BC checkpoints."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

TRAINING_DEPS = ("torch", "tensordict", "rsl_rl", "mujoco", "scipy")


@unittest.skipUnless(
    all(map(find_spec, TRAINING_DEPS)), "requires training environment"
)
class ActionSupervisionTest(unittest.TestCase):
    def test_both_branches_learn_from_actions_only(self):
        import torch
        from tensordict import TensorDict

        from piplus_bc import pretrain
        from piplus_bc.learning import Config, make_actor

        cfg = Config.cpu()
        actor = make_actor(cfg)
        self.assertEqual(actor.latent_bc_weight, 0.0)
        self.assertEqual(actor.slot_ranges(8), [(0, 4), (4, 8)])
        batch = TensorDict(
            {
                "history": torch.randn(8, cfg.history, 72),
                "goal_motion": torch.randn(8, 530),
                "goal_vision": torch.randn(8, 2415),
                "label": torch.randn(8, 22),
            },
            batch_size=[8],
            device=cfg.device,
        )
        # The production optimizers require CUDA graph support.
        optimizer = torch.optim.SGD(actor.parameters(), lr=0.01)
        with patch.object(pretrain, "build_optimizers", return_value=[optimizer]):
            learner = pretrain.Imitation(cfg, actor, weight=0.5)
        with torch.no_grad():
            err = actor(batch) - batch["label"]
            expected = (err / learner.scale).square().mean() * learner.weight

        motion_rows = []
        actor.encoders["motion"].register_forward_hook(
            lambda module, args, out: motion_rows.append(len(out))
        )
        with patch.object(actor, "auxiliary_loss") as aux:
            stats = learner.update(batch)
        aux.assert_not_called()
        self.assertEqual(motion_rows, [4])  # No anchor pass for the vision rows.
        self.assertNotIn("latent", stats)
        torch.testing.assert_close(stats["loss"], expected)
        for module in (*actor.encoders.values(), actor.decoder):
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_legacy_checkpoint_does_not_restore_alignment(self):
        import torch

        from piplus_bc.checkpoint import actor_from
        from piplus_bc.learning import Config, make_actor
        from piplus_bc.onboard.model import motor_spec
        from piplus_bc.reference import DATA, digest, model_id

        cfg = Config.cpu()
        bundle = {
            "config": {**cfg.as_dict(), "align": 0.1},
            "actor": make_actor(cfg).state_dict(),
            "step": 100,
            "motors": motor_spec(),
            "model": model_id(),
            "dataset": digest(DATA / "manifest.json"),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            torch.save(bundle, path)
            actor, restored, step = actor_from(path)
        self.assertEqual(step, 100)
        self.assertNotIn("align", restored.as_dict())
        self.assertEqual(actor.latent_bc_weight, 0.0)
        torch.testing.assert_close(actor.state_dict(), bundle["actor"])
