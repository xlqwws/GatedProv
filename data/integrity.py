"""Reproducible identities for real and synthetic experiment inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping


def fingerprint_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> Dict[str, Any]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    input_path = Path(path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError("input file not found: %s" % input_path)
    digest = hashlib.sha256()
    with input_path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    stat = input_path.stat()
    return {
        "kind": "file",
        "path": str(input_path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": digest.hexdigest(),
    }


def fingerprint_mapping(
    value: Mapping[str, Any], kind: str = "synthetic"
) -> Dict[str, Any]:
    canonical = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {
        "kind": str(kind),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def fingerprint_identity(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract stable content identity, excluding path and modification time."""

    identity: Dict[str, Any] = {
        "kind": str(value["kind"]),
        "sha256": str(value["sha256"]),
    }
    if "size_bytes" in value:
        identity["size_bytes"] = int(value["size_bytes"])
    return identity
