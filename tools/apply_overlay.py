#!/usr/bin/env python3
"""Apply the reviewed ViCST files to a clean, pinned vLLM checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PACKAGE = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.STDOUT
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-dir", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    target = args.vllm_dir.expanduser().resolve(strict=True)
    manifest = json.loads((PACKAGE / "SOURCE_MANIFEST.json").read_text())
    base = manifest["upstream_commit"]
    if target == PACKAGE or target.is_relative_to(PACKAGE):
        parser.error("Use a separate vLLM checkout outside this package.")
    if Path(git(target, "rev-parse", "--show-toplevel")).resolve() != target:
        parser.error("--vllm-dir must be the root of the vLLM checkout.")
    if git(target, "rev-parse", "HEAD") != base:
        parser.error(f"Expected vLLM {manifest['upstream_tag']} at {base}.")
    if git(target, "status", "--porcelain", "--untracked-files=all"):
        parser.error("The target has local changes or untracked files; use a clean checkout.")

    copies = []
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "overlay":
            parser.error(f"Invalid manifest path: {relative}")
        source = PACKAGE / relative
        if source.is_symlink() or not source.resolve().is_relative_to(PACKAGE / "overlay"):
            parser.error(f"Source escapes the overlay: {relative}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["packaged_sha256"]:
            parser.error(f"Package checksum mismatch: {relative}")
        destination = target.joinpath(*relative.parts[1:])
        if any(p.is_symlink() for p in [destination, *destination.parents] if p != target):
            parser.error(f"Refusing a symbolic-link destination: {destination}")
        if destination.exists() and not destination.is_file():
            parser.error(f"Destination is not a regular file: {destination}")
        copies.append((source, destination))

    print(f"Verified {len(copies)} files against vLLM {manifest['upstream_tag']} ({base}).")
    if args.check_only:
        print("Check only: no files were changed.")
        return
    for source, destination in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        destination.chmod(0o755 if source.suffix == ".sh" else 0o644)
    print("Overlay applied. Install this checkout before running ViCST (see README).")


if __name__ == "__main__":
    main()
