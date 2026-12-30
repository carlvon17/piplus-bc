"""Exercise the real CLI in miniature checkouts, without reading project assets."""

import hashlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path


class AssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "checkout"
        self.script = self.root / "scripts/assets.py"
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(
            Path(__file__).resolve().parents[1] / "scripts/assets.py", self.script
        )
        self.archive = self.base / "private.zip"
        self.manifest = self.root / "assets.sha256"
        self.first = "data/样本 1"
        self.last = "weights/model.pt"
        self.entries = [(self.first, b"a"), (self.last, b"weights")]
        self.write_manifest(self.entries)

    def write_manifest(self, entries):
        self.manifest.write_text(
            "".join(
                f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                for name, data in entries
            ),
            encoding="utf-8",
        )

    def write_zip(self, entries):
        with zipfile.ZipFile(self.archive, "w") as bundle, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Duplicate name:")
            for name, data in entries:
                bundle.writestr(name, data)

    def cli(self, action, *, fail=False):
        command = [sys.executable, "-I", "-B", str(self.script), action]
        if action != "check":
            command.append(self.archive.name)
        result = subprocess.run(
            command, cwd=self.base, capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, int(fail), result.stderr)
        if fail:
            self.assertIn("assets:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(list(self.root.glob(".restore-*")))

    def test_round_trip_preserves_matching_files(self):
        self.write_zip(self.entries)
        self.cli("restore")
        self.archive.unlink()
        self.cli("pack")
        with zipfile.ZipFile(self.archive) as bundle:
            self.assertEqual(
                [(k, bundle.read(k)) for k in bundle.namelist()], self.entries
            )
        first = self.root / self.first
        inode = first.stat().st_ino
        (self.root / self.last).unlink()
        self.cli("check", fail=True)
        self.cli("restore")
        self.assertEqual(first.stat().st_ino, inode)
        self.cli("check")

    def test_no_overwrite_or_partial_pack(self):
        self.write_zip(self.entries)
        previous = self.archive.read_bytes()
        self.cli("restore")
        self.cli("pack", fail=True)
        self.assertEqual(self.archive.read_bytes(), previous)
        (self.root / self.first).unlink()
        existing = self.root / self.last
        existing.write_bytes(b"local changes")
        self.cli("restore", fail=True)
        self.assertEqual(existing.read_bytes(), b"local changes")
        self.assertFalse((self.root / self.first).exists())
        (self.root / self.first).write_bytes(b"a")
        self.archive.unlink()
        self.cli("pack", fail=True)
        self.assertFalse(self.archive.exists())

    def test_checks_zip_even_when_files_already_match(self):
        self.write_zip(self.entries)
        self.cli("restore")
        self.write_zip([self.entries[0], (self.last, b"wrong")])
        self.cli("restore", fail=True)
        self.cli("check")

    def test_rejects_invalid_members_before_publishing(self):
        link = zipfile.ZipInfo(self.last)
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for entries in (
            self.entries[:-1],
            self.entries + [self.entries[0]],
            self.entries + [("../escape", b"extra")],
            [self.entries[0], (link, b"weights")],
            [self.entries[0], (self.last, b"incorrect")],
        ):
            with self.subTest(entries=entries):
                self.write_zip(entries)
                self.cli("restore", fail=True)
                self.assertFalse((self.root / self.first).exists())
                self.assertFalse((self.base / "escape").exists())

    def test_rejects_unsafe_manifest_paths(self):
        for name in (
            "../escape",
            str(self.base / "escape"),
            r"nested\escape",
            "C:/escape",
            self.first,
        ):
            with self.subTest(name=name):
                self.write_manifest([self.entries[0], (name, b"value")])
                self.write_zip([self.entries[0], (name, b"value")])
                self.cli("restore", fail=True)
                self.assertFalse((self.root / self.first).exists())
                self.assertFalse((self.base / "escape").exists())

    def test_rejects_symlinked_directory(self):
        (self.root / "weights").symlink_to(self.base, target_is_directory=True)
        self.write_zip(self.entries)
        self.cli("restore", fail=True)
        self.assertFalse((self.base / "model.pt").exists())
        self.assertFalse((self.root / self.first).exists())


if __name__ == "__main__":
    unittest.main()
