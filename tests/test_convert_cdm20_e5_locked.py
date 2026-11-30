import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import convert_cdm20_e5_locked as locked


class LockedE5ConverterTests(unittest.TestCase):
    source = "00000000-0000-0000-0000-000000000001"
    destination = "00000000-0000-0000-0000-000000000002"
    destination2 = "00000000-0000-0000-0000-000000000005"

    def test_file_number_is_strict(self):
        self.assertEqual(
            locked.file_number(Path("ta1-cadets.bin.12.gz")), 12
        )
        with self.assertRaises(ValueError):
            locked.file_number(Path("not-a-shard.gz"))

    def test_event_rows_preserve_direction_and_endpoint_labels(self):
        record = {
            "__record_name": "Event",
            "uuid": "00000000-0000-0000-0000-000000000003",
            "subject": self.source,
            "predicateObject": self.destination,
            "predicateObjectPath": "/tmp/input",
            "type": "EVENT_READ",
            "timestampNanos": 2_000_000_000,
        }

        candidates = list(
            locked._event_rows(
                record,
                {
                    self.source.upper(): "process",
                    self.destination.upper(): "file",
                },
                {
                    self.source.upper(): ["reader"],
                    self.destination.upper(): ["payload"],
                },
                "sample.bin.2.gz",
                10,
            )
        )

        self.assertEqual(len(candidates), 1)
        candidate, event_identifier = candidates[0]
        self.assertNotIn("event_label", candidate)
        row = locked._attach_labels(
            candidate, event_identifier, {self.source.upper()}
        )
        self.assertEqual(row["src"], self.destination.upper())
        self.assertEqual(row["dst"], self.source.upper())
        self.assertEqual(row["src_type"], "file")
        self.assertEqual(row["dst_type"], "process")
        self.assertEqual(row["event_label"], 1)
        self.assertEqual(row["src_label"], 0)
        self.assertEqual(row["dst_label"], 1)

    def test_prefix_selection_is_independent_of_ground_truth(self):
        files = [Path("sample.bin.1.gz"), Path("sample.bin.2.gz")]
        source_upper = self.source.upper()
        destination_upper = self.destination.upper()
        records = {
            "sample.bin.1.gz": [
                {
                    "datum": {
                        "__record_name": "Subject",
                        "uuid": self.source,
                        "cmdLine": "warmup-command",
                    }
                },
                {
                    "datum": {
                        "__record_name": "FileObject",
                        "uuid": self.destination,
                        "path": "/warmup/file",
                    }
                },
            ],
            "sample.bin.2.gz": [
                {
                    "datum": {
                        "__record_name": "Event",
                        "uuid": "00000000-0000-0000-0000-000000000003",
                        "subject": self.source,
                        "predicateObject": self.destination,
                        "type": "EVENT_WRITE",
                        "timestampNanos": 3_000_000_000,
                    }
                },
                {
                    "datum": {
                        "__record_name": "Event",
                        "uuid": "00000000-0000-0000-0000-000000000004",
                        "subject": self.source,
                        "predicateObject": self.destination,
                        "type": "EVENT_WRITE",
                        "timestampNanos": 4_000_000_000,
                    }
                },
            ],
        }

        def fake_records(path):
            return iter(records[path.name])

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            locked, "_numbered_gzip_files", return_value=files
        ), mock.patch.object(
            locked, "iter_ocf_records", side_effect=fake_records
        ):
            root = Path(directory)
            labelled = root / "labelled.jsonl"
            unlabelled = root / "unlabelled.jsonl"
            with mock.patch.object(
                locked,
                "load_ground_truth",
                return_value=({source_upper}, [1]),
            ):
                first_manifest = locked.convert_locked_prefix(
                    root, [root / "truth.csv"], labelled, max_events=2
                )
            with mock.patch.object(
                locked, "load_ground_truth", return_value=(set(), [1])
            ):
                second_manifest = locked.convert_locked_prefix(
                    root, [root / "truth.csv"], unlabelled, max_events=2
                )

            first = [json.loads(line) for line in labelled.read_text().splitlines()]
            second = [json.loads(line) for line in unlabelled.read_text().splitlines()]
            first_hash = locked._sha256_file(labelled)
            second_hash = locked._sha256_file(unlabelled)

        label_fields = {"event_label", "src_label", "dst_label", "attack_id"}
        without_labels = lambda row: {
            key: value for key, value in row.items() if key not in label_fields
        }
        self.assertEqual(
            [without_labels(row) for row in first],
            [without_labels(row) for row in second],
        )
        self.assertEqual([row["event_label"] for row in first], [1, 1])
        self.assertEqual([row["event_label"] for row in second], [0, 0])
        self.assertEqual(first_manifest["events_written"], 2)
        self.assertEqual(second_manifest["events_written"], 2)
        self.assertEqual(
            first_manifest["output_sha256"], first_hash
        )
        self.assertEqual(
            second_manifest["output_sha256"], second_hash
        )
        self.assertNotEqual(
            first_manifest["output_sha256"], second_manifest["output_sha256"]
        )
        self.assertIn("warmup-command", first[0]["src_attribute"])
        self.assertEqual(first[0]["src"], source_upper)
        self.assertEqual(first[0]["dst"], destination_upper)

    def test_dual_predicate_budget_boundary_is_recorded_before_labelling(self):
        files = [Path("sample.bin.2.gz")]
        record = {
            "datum": {
                "__record_name": "Event",
                "uuid": "00000000-0000-0000-0000-000000000003",
                "subject": self.source,
                "predicateObject": self.destination,
                "predicateObject2": self.destination2,
                "type": "EVENT_WRITE",
                "timestampNanos": 5_000_000_000,
            }
        }

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            locked, "_numbered_gzip_files", return_value=files
        ), mock.patch.object(
            locked, "iter_ocf_records", return_value=iter([record])
        ), mock.patch.object(
            locked,
            "load_ground_truth",
            return_value=({self.destination2.upper()}, [1]),
        ), mock.patch.object(
            locked, "_attach_labels", wraps=locked._attach_labels
        ) as attach_labels:
            output = Path(directory) / "boundary.jsonl"
            manifest = locked.convert_locked_prefix(
                Path(directory),
                [Path(directory) / "truth.csv"],
                output,
                max_events=1,
            )
            rows = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(attach_labels.call_count, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dst"], self.destination.upper())
        self.assertEqual(rows[0]["event_label"], 0)
        self.assertTrue(manifest["truncated_source_record"])
        self.assertTrue(manifest["truncated_dual_predicate_record"])
        self.assertEqual(manifest["truncated_source_record_index"], 0)
        self.assertEqual(manifest["truncated_edges_omitted"], 1)
        self.assertEqual(manifest["selected_source_record_index_min"], 0)
        self.assertEqual(manifest["selected_source_record_index_max"], 0)

    def test_duplicate_shard_numbers_are_rejected(self):
        files = [Path("first.bin.2.gz"), Path("second.bin.2.gz")]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            locked, "_numbered_gzip_files", return_value=files
        ), self.assertRaisesRegex(ValueError, "duplicate CDM shard number 2"):
            locked.convert_locked_prefix(
                Path(directory),
                [Path(directory) / "truth.csv"],
                Path(directory) / "unused.jsonl",
                max_events=1,
            )


if __name__ == "__main__":
    unittest.main()
