"""Paths for the source checkout, frozen inputs and disposable outputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT = ROOT / "data/robot"
MOTIONS = ROOT / "data/motions"
AUTHORING = ROOT / "data/authoring"
FIXTURES = ROOT / "data/evaluation/cases"

BC_RUN = ROOT / "artifacts/bc/261228"
CHECKPOINT = BC_RUN / "refine/actor.pt"
BC_PROJECT = ROOT / "deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab"
V2_PROJECT = ROOT / "deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab"
OUTPUTS = ROOT / "outputs"
