#!/usr/bin/env python3
"""Check packaged source checksums and Python syntax without importing vLLM."""

import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
listed = {entry["path"] for entry in manifest["files"]}
actual = {
    p.relative_to(root).as_posix()
    for p in (root / "overlay").rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
}
if listed != actual:
    raise SystemExit(f"Manifest mismatch: {sorted(listed ^ actual)}")
for entry in manifest["files"]:
    p = root / entry["path"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != entry["packaged_sha256"]:
        raise SystemExit(f"Checksum mismatch: {entry['path']}")
python_files = [p for folder in ("overlay", "tools") for p in (root / folder).rglob("*.py")]
for p in python_files:
    ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
print(f"OK: {len(listed)} source checksums and {len(python_files)} Python syntax checks.")
