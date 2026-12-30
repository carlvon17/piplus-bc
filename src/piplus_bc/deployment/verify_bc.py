"""Run the packaged BotLab project with the V4 referee, without controlling it."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mujoco
import numpy as np
import torch
from botlab import open_headless

from piplus_bc.checkpoint import actor_from
from piplus_bc.course import EDITION, REASONS, adjudicate, fixtures
from piplus_bc.learning import VisualController
from piplus_bc.physics import Simulation, initial_state
from piplus_bc.sensors import Sensors

from ..paths import BC_PROJECT, CHECKPOINT, OUTPUTS
from .export_bc import SOURCE, ProjectRGBD


class Referee:
    """Score every actual BotLab state in a private MjData. No replay or control."""

    def __init__(self, physics):
        self.live = physics.data
        self.sim = Simulation(model=physics.model)
        self.sim.counts[0] = 3
        self.dummy = np.zeros(22)
        self.minimum = np.full(2, np.inf)
        self.stats = []

    def sample(self, frame):
        sim = self.sim
        d = sim.data[0]
        d.qpos[:] = self.live.qpos
        d.qvel[:] = self.live.qvel
        d.time = self.live.time
        # Zero integration steps runs pd.cc's mj_forward + final observe only.
        sim.native.pi_step(
            1,
            1,
            sim.ptr_m.ctypes.data,
            sim.ptr_d.ctypes.data,
            sim.counts.ctypes.data,
            self.dummy.ctypes.data,
            sim.kp.ctypes.data,
            sim.kd.ctypes.data,
            sim.ids.ctypes.data,
            0,
            1,
            sim.state.ctypes.data,
            sim.stats.ctypes.data,
        )
        self.stats.append(sim.stats[0].copy())

    def finish_step(self):
        assert len(self.stats) == 20
        info = np.stack(self.stats)
        self.stats.clear()
        result = info[-1].copy()
        result[0] = info[:, 0].min()
        result[1] = info[:, 1].max()
        self.minimum = np.minimum(self.minimum, [result[0], info[:, 6].min()])
        return self.sim.state[0], result


class Compare:
    """Check the exported graphs against the training code on live sensor samples."""

    def __init__(self, scene):
        self.cam = ProjectRGBD()
        self.actor = VisualController(actor_from(CHECKPOINT)[0]).eval()
        self.reset(scene)

    def reset(self, scene):
        self.sensors = Sensors(
            1, "cpu", None, self.actor.motors.rest, False, self.cam.cam
        )
        self.sensors.reset(
            torch.tensor([0]), torch.tensor([scene.command.tolist()]).float()
        )
        self.steps = self.frames = 0
        self.prev = torch.zeros(1, 22)
        self.image = None
        self.errors = [0.0, 0.0]
        self.first = None

    def __call__(self, node, resource, feeds, outputs, elapsed_ns):
        def tensor(x):
            return torch.from_numpy(np.array(x, dtype=np.float32, copy=True)).view(
                1, -1
            )

        if "frame" in feeds:
            assert self.steps == 2 * self.frames
            self.frames += 1
            projected = self.cam(tensor(feeds["frame"]))
            diff = (tensor(outputs["features"]) - projected).abs().max().item()
            self.errors[0] = max(self.errors[0], diff)
            grid, lines = projected.split([2400, 8], 1)
            self.image = grid.reshape(1, 2, 40, 30), lines.reshape(1, 2, 4)
            return
        if self.steps == 0:
            assert not np.any(feeds["state"])
            self.first = [
                np.array(outputs[key], copy=True)
                for key in ("target_rad", "next_state")
            ]
        assert (self.image is None) == bool(self.steps % 2)
        down, gyro, q, dq = tensor(feeds["obs"])[:, :50].split([3, 3, 22, 22], 1)
        s = self.sensors
        s.read(down, gyro, q, dq, self.prev, measurement=self.image)
        self.image = None
        ref = self.actor(s.history, s.grid, s.lines, s.goal)
        actual = tensor(outputs["target_rad"])
        assert torch.isfinite(actual).all()
        self.errors[1] = max(self.errors[1], (ref - actual).abs().max().item())
        self.prev = actual - s.rest
        self.steps += 1


@torch.inference_mode()
def verify(root):
    (scene,) = fixtures("original")
    with open_headless(root) as run:
        run.reset()
        d = run.physics.data
        np.testing.assert_allclose(
            np.r_[d.qpos, d.qvel], initial_state(scene.start_xyyaw)
        )
        referee, compare = Referee(run.physics), Compare(scene)
        run.session.registerSubstepObserver(referee.sample)
        run.session.add_inference_observer(compare)
        hold = 0
        passed = None
        for t in range(1, scene.budget_steps + 1):
            run.step()
            state, stats = referee.finish_step()
            dist = float(np.linalg.norm(state[:2] - scene.goal_xyyaw[:2]))
            code, hold = adjudicate(
                state,
                stats,
                np.array(scene.goal_xyyaw),
                scene.far,
                t,
                hold,
                scene.budget_steps,
            )
            if int(code) in (2, 3, 4):
                raise RuntimeError(f"{REASONS[int(code)]} at step {t}")
            if int(code) == 1 and passed is None:
                passed = t
        assert run.completed and passed and int(code) == 1
        assert (
            compare.steps == scene.budget_steps and compare.frames == compare.steps // 2
        )
        first = compare.first
        result = {
            "scene": scene.id,
            "mujoco": mujoco.__version__,
            "success_s": passed / 50,
            "duration_s": t / 50,
            "end_distance_m": dist,
            "min_box_gap_m": float(referee.minimum[1]),
            "min_support_margin_m": float(referee.minimum[0]),
            "steps": compare.steps,
            "images_processed": compare.frames,
            "max_feature_error": compare.errors[0],
            "max_target_error_rad": compare.errors[1],
        }
        assert max(compare.errors) < 1e-5, compare.errors
        run.reset()
        compare.reset(scene)
        run.step()
        for old, new in zip(first, compare.first, strict=True):
            np.testing.assert_array_equal(old, new)
        result["identical_reset"] = True
        return result


def main():
    assert (
        EDITION == "v4"
        and hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == SOURCE
    )
    torch.set_num_threads(1)
    project_dir = Path(os.environ.get("PI_BOTLAB_RESULTS", BC_PROJECT.parent))
    archive = project_dir / (BC_PROJECT.name + ".zip")
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        assert z.testzip() is None
        project = json.loads(z.read("botlab.project.json"))
        assert project["format"] == "botlab-project" and project["version"] == 1
        assert set(z.namelist()) == {
            "botlab.project.json",
            *project["files"],
            *(item["path"] for item in project["assets"]),
        }
        z.extractall(tmp)
        result = verify(Path(tmp))
    result["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    result["checkpoint_sha256"] = SOURCE
    print(json.dumps(result, indent=2))
    reports = OUTPUTS / "verification"
    reports.mkdir(exist_ok=True, parents=True)
    (reports / archive.name.replace(".botlab.zip", ".verification.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
