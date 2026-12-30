"""Rebuild the V2 BotLab package without changing the reference project."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from ..paths import OUTPUTS, V2_PROJECT
from .export_lanes import export_lanes
from .gate import export as export_policy


def main():
    directory = Path(os.environ.get("PI_BOTLAB_RESULTS", OUTPUTS / "v2"))
    project = directory / V2_PROJECT.name
    archive = project.with_suffix(".botlab.zip")
    if archive.exists() or project.exists():
        raise FileExistsError(
            f"Choose an unused PI_BOTLAB_RESULTS directory: {directory}"
        )
    shutil.copytree(
        V2_PROJECT,
        project,
        ignore=shutil.ignore_patterns(
            "supervised.onnx",
            "lanes.onnx",
            "botlab.project.json",
            "__pycache__",
            ".DS_Store",
        ),
    )
    models = project / "assets/models"
    export_policy(models / "supervised.onnx")
    export_lanes(models / "lanes.onnx")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "botlab._cli",
            "build",
            str(project),
            "--out",
            str(archive),
        ],
        check=True,
    )
    with ZipFile(archive) as bundle:
        (project / "botlab.project.json").write_bytes(
            bundle.read("botlab.project.json")
        )


if __name__ == "__main__":
    main()
