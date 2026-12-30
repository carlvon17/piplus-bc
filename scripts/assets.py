"""Check or move private assets using the checkout's trusted assets.sha256."""

import argparse
import hashlib
import os
import re
import stat
import tempfile
import unicodedata
import zipfile
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local(name):
    path = ROOT / name
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f"Refusing symlink: {part}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a regular file: {name}")
    return path


def manifest():
    files = {}
    seen = set()
    lines = local("assets.sha256").read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, 1):
        match = re.fullmatch(r"([0-9a-fA-F]{64})  ([^\\:\x00]+)", line)
        if not match or any(p in ("", ".", "..") for p in match[2].split("/")):
            raise ValueError(
                f"Invalid path or checksum in assets.sha256 line {line_no}"
            )
        name = match[2]
        key = unicodedata.normalize("NFC", name).casefold()
        if key in seen:
            raise ValueError(f"Duplicate path in assets.sha256: {name}")
        seen.add(key)
        files[name] = match[1].lower()
    if not files:
        raise ValueError("Empty assets.sha256")
    return files


def verify(source, label, expected, output=None):
    digest = hashlib.sha256()
    while block := source.read(1024 * 1024):
        digest.update(block)
        if output is not None:
            output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {label}")


def check(files):
    for name, digest in files.items():
        with local(name).open("rb") as source:
            verify(source, name, digest)


def pack(files, archive):
    if archive.exists() or archive.is_symlink():
        raise ValueError(f"Choose a new archive path, already exists: {archive}")
    # Stage alongside the destination. link() publishes without replacing a file.
    with tempfile.NamedTemporaryFile(dir=archive.parent) as tmp:
        with zipfile.ZipFile(tmp, "w") as bundle:
            for name, digest in files.items():
                with local(name).open("rb") as source, bundle.open(name, "w") as out:
                    verify(source, name, digest, out)
        tmp.flush()
        os.link(tmp.name, archive)


def validate_entries(bundle, files):
    missing = set(files)
    for entry in bundle.infolist():
        name = entry.orig_filename
        if name != entry.filename or name not in missing:
            raise ValueError(f"Unexpected or duplicate archive member: {name!r}")
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if mode not in (0, stat.S_IFREG) or entry.external_attr & 0x10:
            raise ValueError(f"Not a regular archive member: {name!r}")
        # Our uncompressed ZIPs avoid expanding arbitrary compressed input on disk.
        if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
            raise ValueError(f"Use an unencrypted ZIP created by pack: {name!r}")
        missing.remove(name)
    if missing:
        raise ValueError(f"Missing archive member: {min(missing)}")


def restore(files, archive):
    if archive.is_symlink() or not archive.is_file():
        raise ValueError(f"Expected a regular ZIP file: {archive}")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".restore-") as tmp:
        pending = {}
        with zipfile.ZipFile(archive) as bundle:
            validate_entries(bundle, files)
            for name, digest in files.items():
                path = local(name)
                with bundle.open(name) as source:
                    if path.exists():
                        with path.open("rb") as current:
                            verify(
                                current,
                                f"existing {name} (move it aside first)",
                                digest,
                            )
                        verify(source, f"archive {name}", digest)
                    else:
                        pending[name] = Path(tmp) / str(len(pending))
                        with pending[name].open("xb") as out:
                            verify(source, f"archive {name}", digest, out)

        # Only publish after every member and existing file has been verified.
        with ExitStack() as rollback:
            for name, staged in pending.items():
                target = local(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(staged, target)
                rollback.callback(target.unlink)
            rollback.pop_all()
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="Verify all local files")
    for action, help_text in (
        ("pack", "Create a new ZIP"),
        ("restore", "Add missing files"),
    ):
        commands.add_parser(action, help=help_text).add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        files = manifest()
        if args.action == "check":
            check(files)
            print(f"Verified {len(files)} assets.")
        elif args.action == "pack":
            pack(files, args.archive)
            print(f"Packed {len(files)} private assets into {args.archive}.")
        else:
            added = restore(files, args.archive)
            print(f"Restored {added} files, kept {len(files) - added} matching files.")
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError, EOFError) as error:
        parser.exit(1, f"assets: {error}\n")


if __name__ == "__main__":
    main()
