"""Stage native simulation and export inputs from the two frozen BotLab ZIPs."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from assets import check, local

from piplus_bc.paths import BC_PROJECT, ROBOT, ROOT, V2_PROJECT


def prepare():
    reports = {
        BC_PROJECT: BC_PROJECT.with_suffix(".verification.json"),
        V2_PROJECT: V2_PROJECT.parent / "validation/native-01.json",
    }
    pending = {}
    with TemporaryDirectory(dir=ROOT, prefix=".restore-") as tmp:
        for project, report in reports.items():
            archive = project.with_suffix(".botlab.zip")
            expected = json.loads(report.read_text())["archive_sha256"]
            check({archive.relative_to(ROOT): expected})
            with ZipFile(archive) as bundle:
                for name in bundle.namelist():
                    if not (
                        name.startswith("assets/") or name == "config/robot.preset.yaml"
                    ):
                        continue
                    if ".." in Path(name).parts or "\\" in name:
                        raise ValueError(f"Unsafe archive name: {name}")
                    targets = [project / name]
                    # Simulation uses the original MJCF, never the deployment scene.
                    if project == BC_PROJECT and (
                        name.startswith("assets/robot/meshes/")
                        or name == "assets/robot/carpet.png"
                    ):
                        targets.append(ROBOT / name.removeprefix("assets/robot/"))
                    data = bundle.read(name)
                    for dest in targets:
                        path = local(dest.relative_to(ROOT))
                        if path.exists():
                            if path.read_bytes() != data:
                                raise ValueError(
                                    f"Local asset differs from {archive.name}: {path}"
                                )
                            continue
                        staged = Path(tmp) / str(len(pending))
                        staged.write_bytes(data)
                        pending[path] = staged
        with ExitStack() as rollback:
            for path, staged in pending.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(staged, path)
                rollback.callback(path.unlink)
            rollback.pop_all()
    if pending:
        print(f"Prepared {len(pending)} local files from the BotLab ZIPs.")


if __name__ == "__main__":
    prepare()
