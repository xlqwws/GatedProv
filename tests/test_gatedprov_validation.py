import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from data import event_schema_from_mapping, validate_jsonl
from experiments.validate_data import main


def _record(timestamp=1.0, label=0):
    return {
        "src": "process-1",
        "dst": "file-1",
        "src_type": "process",
        "dst_type": "file",
        "event_type": "read",
        "timestamp": timestamp,
        "src_attribute": {"command": "cat /tmp/a"},
        "dst_attribute": {"path": "/tmp/a"},
        "event_label": label,
    }


class JsonlValidationTests(unittest.TestCase):
    def _write_jsonl(self, directory, records):
        path = Path(directory) / "events.jsonl"
        path.write_text(
            "\n".join(
                item if isinstance(item, str) else json.dumps(item)
                for item in records
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_valid_stream_reports_coverage_types_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_jsonl(
                directory,
                [_record(2.0, 1), _record(1.0, None), _record(1.0, 0)],
            )
            report = validate_jsonl(str(path))
        self.assertTrue(report.is_valid)
        self.assertEqual(report.valid_records, 3)
        self.assertEqual(report.timestamp_inversions, 1)
        self.assertEqual(report.equal_timestamp_pairs, 1)
        self.assertEqual(report.positive_records, 1)
        self.assertAlmostEqual(report.label_coverage, 2.0 / 3.0)
        self.assertEqual(report.node_types, ("file", "process"))
        self.assertEqual(report.event_types, ("read",))

    def test_invalid_records_are_counted_and_error_storage_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_jsonl(directory, ["not-json", {}, _record()])
            report = validate_jsonl(str(path), max_errors=1)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.invalid_records, 2)
        self.assertEqual(report.valid_records, 1)
        self.assertEqual(len(report.issues), 1)

    def test_custom_schema_maps_external_keys(self):
        schema = event_schema_from_mapping(
            {
                "src": "subject",
                "dst": "object",
                "timestamp": "time_ns",
            }
        )
        record = _record()
        record["subject"] = record.pop("src")
        record["object"] = record.pop("dst")
        record["time_ns"] = record.pop("timestamp")
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_jsonl(directory, [record])
            report = validate_jsonl(str(path), schema=schema)
        self.assertTrue(report.is_valid)

    def test_unknown_schema_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid data.schema"):
            event_schema_from_mapping({"unknown": "field"})

    def test_cli_exit_code_can_enforce_source_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_jsonl(directory, [_record(2.0), _record(1.0)])
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "data:\n  input_path: %s\n  schema: {}\n" % str(path).replace("\\", "/"),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                exit_code = main(
                    [
                        "--config",
                        str(config_path),
                        "--fail-on-order",
                        "--max-errors",
                        "2",
                    ]
                )
        self.assertEqual(exit_code, 3)


if __name__ == "__main__":
    unittest.main()
