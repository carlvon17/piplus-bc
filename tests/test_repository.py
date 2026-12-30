"""Public checks for the frozen experiment. No models, SDK or GPU required."""

import hashlib
import json
import unittest
from collections import Counter
from zipfile import ZipFile

from piplus_bc.paths import (
    AUTHORING,
    BC_PROJECT,
    BC_RUN,
    CHECKPOINT,
    FIXTURES,
    MOTIONS,
    ROOT,
    V2_PROJECT,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digests(path):
    return {
        name: value
        for value, name in (
            row.split("  ", 1) for row in path.read_text(encoding="utf-8").splitlines()
        )
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = digests(ROOT / "assets.sha256")
        cls.training = read(BC_RUN.parent / "training.json")

    def asset_digest(self, path):
        return self.assets[path.relative_to(ROOT).as_posix()]

    def test_motion_bank(self):
        path = MOTIONS / "manifest.json"
        bank = read(path)
        self.assertEqual(digest(path), self.training["dataset"])
        self.assertEqual(
            digest(AUTHORING / "source_layouts.json"), bank["layout_sha256"]
        )
        self.assertEqual(digest(AUTHORING / "sightline/arc.npz"), bank["arm_sha256"])
        self.assertEqual(
            Counter(c["split"] for c in bank["clips"]),
            {"train": 176, "validation": 36, "calibration": 1},
        )
        self.assertEqual(len(set(c["path"] for c in bank["clips"])), 213)
        for clip in bank["clips"]:
            self.assertEqual(self.asset_digest(MOTIONS / clip["path"]), clip["sha256"])
        expected = {CHECKPOINT, *(MOTIONS / c["path"] for c in bank["clips"])}
        self.assertEqual({ROOT / name for name in self.assets}, expected)

    def test_evaluation_fixtures(self):
        expected = digests(FIXTURES.parent / "fixtures.sha256")
        actual = {f"cases/{p.name}": digest(p) for p in FIXTURES.glob("*.jsonl")}
        self.assertEqual(len(actual), 7)
        self.assertEqual(actual, expected)

    def test_training_and_deployment_lineage(self):
        (run,) = self.training["runs"]
        self.assertEqual((run["seed"], run["updates"]), (261228, 8000))
        self.assertEqual(
            [(s["stage"], s["step"]) for s in run["stages"]],
            [("init", 5000), ("refine", 3000)],
        )
        self.assertEqual(self.asset_digest(CHECKPOINT), run["stages"][-1]["sha256"])
        record = read(BC_PROJECT.with_suffix(".verification.json"))
        self.assertEqual(self.asset_digest(CHECKPOINT), record["checkpoint_sha256"])
        self.assertEqual(
            digest(BC_PROJECT.with_suffix(".botlab.zip")),
            record["archive_sha256"],
        )
        lap_digest = digest(V2_PROJECT.with_suffix(".botlab.zip"))
        for site in ("01", "02", "03", "empty"):
            lap = read(V2_PROJECT.parent / "validation" / f"native-{site}.json")
            self.assertTrue(
                lap["clean_lap"] and lap["identical_first_step_after_reset"]
            )
            self.assertEqual(lap_digest, lap["archive_sha256"])

    def test_botlab_file_inventory(self):
        for project in (BC_PROJECT, V2_PROJECT):
            info = read(project / "botlab.project.json")
            names = [
                "botlab.project.json",
                *info["files"],
                *(asset["path"] for asset in info["assets"]),
            ]
            with ZipFile(project.with_suffix(".botlab.zip")) as bundle:
                self.assertCountEqual(bundle.namelist(), names)
                self.assertIsNone(bundle.testzip())
                for name in names:
                    if name.startswith("assets/") or name == "config/robot.preset.yaml":
                        self.assertGreater(bundle.getinfo(name).file_size, 0)
                    else:
                        self.assertEqual(
                            bundle.read(name), (project / name).read_bytes()
                        )


if __name__ == "__main__":
    unittest.main()
