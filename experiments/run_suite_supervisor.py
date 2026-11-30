"""Wait for continual completion, then launch remaining formal studies."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, int(pid)
        )
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except (OSError, SystemError):
        return False
    return True


def _wait_for_completed(status_path: Path, pid: int, poll_seconds: float) -> None:
    while True:
        if status_path.is_file():
            state = json.loads(status_path.read_text(encoding="utf-8"))
            if state.get("state") == "completed":
                return
            if state.get("state") == "failed":
                raise RuntimeError(
                    "continual run failed: %s" % state.get("error", "unknown error")
                )
        if not _process_exists(pid):
            raise RuntimeError(
                "continual process exited without a completed status"
            )
        time.sleep(poll_seconds)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", required=True, type=int)
    parser.add_argument("--continual-status", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--events-per-phase", required=True, type=int)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0.0:
        parser.error("--poll-seconds must be positive")
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    _wait_for_completed(
        Path(args.continual_status).resolve(),
        args.wait_pid,
        args.poll_seconds,
    )
    common = [
        "--config",
        str(Path(args.config).resolve()),
        "--input",
        str(Path(args.input).resolve()),
        "--events-per-phase",
        str(args.events_per_phase),
        "--resume",
    ]
    for module, directory in (
        ("experiments.run_static", "static"),
        ("experiments.run_ablation", "ablation"),
    ):
        command = [
            sys.executable,
            "-m",
            module,
            *common,
            "--output-dir",
            str(output_root / directory),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "%s exited with code %d" % (module, completed.returncode)
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
