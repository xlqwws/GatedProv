"""Crash-safe experiment status and single-writer run locking."""

from __future__ import annotations

import json
import os
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from data import fingerprint_identity


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Replace a JSON document atomically within its destination directory."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".%s.%s.tmp" % (path.name, uuid.uuid4().hex))
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(value), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


class RunLock:
    """Exclusive output-directory lock with token-checked release."""

    def __init__(self, path: Path, force: bool = False) -> None:
        self.path = Path(path)
        self.force = bool(force)
        self.token = uuid.uuid4().hex
        self.acquired = False

    def acquire(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.force and self.path.exists():
            self.path.unlink()
        payload = {
            "version": 1,
            "token": self.token,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": _utc_now(),
        }
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            descriptor = os.open(str(self.path), flags)
        except FileExistsError as error:
            details = self.path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                "experiment output is locked by another run: %s\n%s"
                % (self.path, details.strip())
            ) from error
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        self.acquired = True
        return self

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and payload.get("token") == self.token:
            self.path.unlink(missing_ok=True)
        self.acquired = False

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.release()


class ExperimentStatus:
    """Atomic phase-level journal for observing and resuming a run."""

    def __init__(self, path: Path, input_fingerprint: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.input_fingerprint = dict(input_fingerprint)
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            previous = state.get("input_fingerprint")
            if not isinstance(previous, Mapping) or fingerprint_identity(
                previous
            ) != fingerprint_identity(self.input_fingerprint):
                raise ValueError(
                    "existing run status belongs to different input data"
                )
            self.state: Dict[str, Any] = dict(state)
        else:
            now = _utc_now()
            self.state = {
                "version": 1,
                "state": "created",
                "input_fingerprint": self.input_fingerprint,
                "started_at": now,
                "updated_at": now,
                "variants": {},
            }

    def _write(self) -> None:
        self.state["updated_at"] = _utc_now()
        atomic_write_json(self.path, self.state)

    def mark_running(self) -> None:
        self.state["state"] = "running"
        self.state.pop("error", None)
        self._write()

    def update_variant(
        self,
        seed: int,
        strategy: str,
        status: str,
        last_completed_phase: int,
        checkpoint: Optional[str],
    ) -> None:
        key = "seed_%d__%s" % (int(seed), str(strategy))
        self.state.setdefault("variants", {})[key] = {
            "seed": int(seed),
            "strategy": str(strategy),
            "status": str(status),
            "last_completed_phase": int(last_completed_phase),
            "checkpoint": checkpoint,
            "updated_at": _utc_now(),
        }
        self._write()

    def mark_complete(self) -> None:
        self.state["state"] = "completed"
        self.state["completed_at"] = _utc_now()
        self._write()

    def mark_failed(self, error: str) -> None:
        self.state["state"] = "failed"
        self.state["error"] = str(error)
        self._write()
