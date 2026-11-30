import json
import tempfile
import unittest
from pathlib import Path

from data import fingerprint_file, fingerprint_identity
from experiments.run_state import ExperimentStatus, RunLock


class InputIntegrityTests(unittest.TestCase):
    def test_file_fingerprint_changes_with_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text("first\n", encoding="utf-8")
            first = fingerprint_file(str(path))
            same = fingerprint_file(str(path))
            path.write_text("second\n", encoding="utf-8")
            second = fingerprint_file(str(path))

        self.assertEqual(fingerprint_identity(first), fingerprint_identity(same))
        self.assertNotEqual(first["sha256"], second["sha256"])


class RunStateTests(unittest.TestCase):
    def test_lock_rejects_concurrent_writer_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.lock"
            first = RunLock(path).acquire()
            try:
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    RunLock(path).acquire()
            finally:
                first.release()
            self.assertFalse(path.exists())
            with RunLock(path):
                self.assertTrue(path.exists())
            self.assertFalse(path.exists())

    def test_status_is_atomic_and_rejects_different_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_status.json"
            fingerprint = {"kind": "file", "sha256": "abc", "size_bytes": 9}
            status = ExperimentStatus(path, fingerprint)
            status.mark_running()
            status.update_variant(13, "prototype_distill", "running", 2, "x.pt")
            status.mark_complete()
            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(stored["state"], "completed")
            self.assertEqual(
                stored["variants"]["seed_13__prototype_distill"]["last_completed_phase"],
                2,
            )
            with self.assertRaisesRegex(ValueError, "different input"):
                ExperimentStatus(
                    path,
                    {"kind": "file", "sha256": "other", "size_bytes": 9},
                )
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
