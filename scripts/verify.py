"""Cross-check the local assets against training and simulation records."""

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

from piplus_bc.checkpoint import actor_from
from piplus_bc.course import fixtures
from piplus_bc.paths import (
    AUTHORING,
    BC_PROJECT,
    BC_RUN,
    CHECKPOINT,
    FIXTURES,
    MOTIONS,
    V2_PROJECT,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch: {path}")


def verify_project(project, expected):
    archive = project.with_suffix(".botlab.zip")
    check(archive, expected)
    description = read(project / "botlab.project.json")
    entries = {
        "botlab.project.json",
        *description["files"],
        *(asset["path"] for asset in description["assets"]),
    }
    with ZipFile(archive) as bundle:
        if len(bundle.namelist()) != len(entries) or set(bundle.namelist()) != entries:
            raise ValueError(f"Invalid project manifest in {archive}")
        for name in entries:
            if bundle.read(name) != (project / name).read_bytes():
                raise ValueError(f"Project differs from archive: {project / name}")
    print(f"Verified {project.name}: {len(entries)} files")


def main():
    manifest = read(MOTIONS / "manifest.json")
    report = read(BC_RUN.parent / "training.json")["runs"][0]
    check(AUTHORING / "source_layouts.json", manifest["layout_sha256"])
    check(AUTHORING / "sightline/arc.npz", manifest["arm_sha256"])
    for path in FIXTURES.glob("*.jsonl"):
        fixtures(path.stem)
    clips = manifest["clips"]
    if Counter(c["split"] for c in clips) != {
        "train": 176,
        "validation": 36,
        "calibration": 1,
    }:
        raise ValueError("Unexpected motion splits")
    for clip in clips:
        check(MOTIONS / clip["path"], clip["sha256"])
    for stage in report["stages"]:
        path = BC_RUN / stage["stage"] / "actor.pt"
        check(path, stage["sha256"])
        _, cfg, step = actor_from(path)
        if (cfg.seed, step) != (261228, stage["step"]):
            raise ValueError(f"Unexpected checkpoint metadata in {path}")
    print(f"Verified {len(clips)} motions and both supervised checkpoints")
    record = read(BC_PROJECT.with_suffix(".verification.json"))
    check(CHECKPOINT, record["checkpoint_sha256"])
    verify_project(BC_PROJECT, record["archive_sha256"])
    lap = read(V2_PROJECT.parent / "validation/native-01.json")
    verify_project(V2_PROJECT, lap["archive_sha256"])


if __name__ == "__main__":
    main()
