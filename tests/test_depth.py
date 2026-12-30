"""Fast deterministic tests for handoff logic, without MuJoCo or ONNX inference."""

import sys
import unittest
from itertools import pairwise
from types import SimpleNamespace
from zipfile import ZipFile

import yaml

from piplus_bc.paths import V2_PROJECT as PROJECT

sys.path.insert(0, str(PROJECT))
from navigation import ALIGN, AVOID, LIMITS, RECOVER, TRACK, Driver, lane


def config(name):
    return yaml.safe_load((PROJECT / "config" / name).read_text())


def image(visible=0, forward=0, distance=2.0, lines=True):
    row = [0.0] * 80
    if lines:
        for j in (29, 30, 49, 50):
            row[j] = 2.0
    return row * 6 + [visible, forward, distance, 5000.0]


class NavigationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config("runtime.yaml")
        self.driver = Driver(self.cfg)
        self.driver.t = 50
        self.box = image(32, 28, self.cfg["handoff_m"])

    def advance(self, frames, sample):
        for _ in range(frames):
            self.driver.watch(sample)
            self.driver.t += 2  # fresh 25 Hz observation on a 50 Hz controller

    def test_pair_and_single_line(self):
        for obs in (image(), [0.0] * 29 + [2.0, 2.0] + [0.0] * 49):
            self.assertAlmostEqual(lane(obs)[0][1], 0.0)
        self.advance(1, image())
        self.assertGreater(self.driver.follow()[0], 0)
        self.advance(25, image(lines=False))
        self.assertEqual(self.driver.follow(), [0.0, 0.0, 0.0])
        self.advance(1, image())
        self.assertGreater(self.driver.follow()[0], 0)

    def test_reject_transient_and_cancel_false_alarm(self):
        self.advance(6, image(40, 0))
        self.advance(6, image(32, 32, 1.15))
        self.advance(2, self.box)
        self.advance(1, image())
        self.assertEqual(self.driver.mode, TRACK)
        self.advance(3, self.box)
        self.assertEqual(self.driver.mode, ALIGN)
        self.advance(1, image())
        self.assertEqual(self.driver.follow(), [0.0, 0.0, 0.0])
        self.advance(14, image())
        self.assertEqual(self.driver.mode, TRACK)

    def test_continuous_absence_then_rearm(self):
        self.advance(55, self.box)
        self.assertEqual(self.driver.mode, AVOID)
        self.advance(109, image())
        self.assertEqual(self.driver.mode, AVOID)
        self.advance(1, image(32, 0))  # side of the box is still visible
        self.assertEqual(self.driver.clear, 0)
        self.advance(109, image())
        self.assertEqual(self.driver.mode, AVOID)
        self.advance(1, image())
        self.assertEqual(self.driver.mode, RECOVER)
        self.advance(32, image())
        self.assertEqual(self.driver.mode, TRACK)
        self.advance(55, self.box)
        self.assertEqual(self.driver.mode, AVOID)
        self.driver.reset()
        self.assertEqual(self.driver.mode, TRACK)
        self.assertFalse(any(self.driver.history))
        self.assertFalse(self.driver.visible)

    def test_replay_without_explicit_reset_matches_cold_start(self):
        inputs = {
            "pixels": image(),
            "gravity": [0, 0, -1],
            "gyro": [0.0] * 3,
            "q": [0.0] * 22,
            "dq": [0.0] * 22,
        }
        actuators = {"raw": [0.5] * 20, "v4": [0.2] * 22}
        self.advance(55, self.box)
        self.advance(45, image())
        prior = SimpleNamespace(index=250)
        self.driver.observe(inputs, prior)
        self.driver.choose(actuators, prior)
        self.assertEqual(self.driver.mode, AVOID)
        self.assertGreater(self.driver.clear, 0)

        cold = Driver(self.cfg)
        for i in range(6):
            frame = SimpleNamespace(index=i)
            self.assertEqual(
                self.driver.observe(inputs, frame), cold.observe(inputs, frame)
            )
            self.assertEqual(
                self.driver.choose(actuators, frame), cold.choose(actuators, frame)
            )
        self.assertEqual(self.driver.t, 6)

    def test_depth_dropout_cannot_be_clear(self):
        self.advance(1, image())
        invalid = image(lines=False)
        invalid[-1] = 0.0
        self.advance(2, invalid)
        self.assertEqual(self.driver.follow(), [0.0, 0.0, 0.0])
        self.advance(60, self.box)
        self.assertEqual(self.driver.mode, AVOID)
        self.advance(95, image())
        self.advance(120, invalid)
        self.assertEqual(self.driver.mode, AVOID)
        self.assertEqual(self.driver.clear, 0)

    def test_single_edge_crosses_camera_axis(self):
        pixels = image(lines=False)
        for k, j in enumerate([37, 38, 40, 42, 45, 47]):
            pixels[80 * k + j] = 3.0
        centers = lane(pixels)
        self.assertTrue(all(y > 0 for x, y, n in centers))
        self.assertLess(max(abs(a[1] - b[1]) for a, b in pairwise(centers)), 0.12)

    def test_joint_limits_follow_preset(self):
        with ZipFile(PROJECT.with_suffix(".botlab.zip")) as bundle:
            preset = yaml.safe_load(bundle.read("config/robot.preset.yaml"))
        self.assertEqual(
            LIMITS, [preset["limits"]["position"][j] for j in preset["jointNames"]]
        )


if __name__ == "__main__":
    unittest.main()
