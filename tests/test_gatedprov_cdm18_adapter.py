import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from data.adapters import CDM18Adapter, convert_cdm18, load_ground_truth_nodes
from data.validation import validate_jsonl


PREFIX = "com.bbn.tc.schema.avro.cdm18."


def _datum(kind, payload):
    return {"datum": {PREFIX + kind: payload}, "CDMVersion": "18"}


def _subject(identifier="S1"):
    return _datum(
        "Subject",
        {
            "uuid": identifier,
            "type": "SUBJECT_PROCESS",
            "cid": 42,
            "cmdLine": {"string": "cat /tmp/a"},
            "properties": {"map": {"host": "cadets"}},
        },
    )


def _file(identifier="F1"):
    return _datum(
        "FileObject",
        {
            "uuid": identifier,
            "type": "FILE_OBJECT_FILE",
            "properties": {"map": {}},
        },
    )


def _event(event_type="EVENT_READ", timestamp=2_000_000_000):
    return _datum(
        "Event",
        {
            "uuid": "E1",
            "type": event_type,
            "subject": {PREFIX + "UUID": "S1"},
            "predicateObject": {PREFIX + "UUID": "F1"},
            "predicateObjectPath": {"string": "/tmp/a"},
            "predicateObject2": None,
            "predicateObject2Path": None,
            "timestampNanos": timestamp,
            "properties": {"map": {"exec": "cat", "ppid": "1"}},
        },
    )


class CDM18AdapterTests(unittest.TestCase):
    def test_read_edge_is_reversed_and_attributes_are_preserved(self):
        adapter = CDM18Adapter(ground_truth={"F1": ("attack-a",)})
        self.assertEqual(adapter.consume(_subject()), ())
        self.assertEqual(adapter.consume(_file()), ())
        converted = adapter.consume(_event())

        self.assertEqual(len(converted), 1)
        event = converted[0]
        self.assertEqual((event["src"], event["dst"]), ("F1", "S1"))
        self.assertEqual(
            (event["src_type"], event["dst_type"]),
            ("FILE_OBJECT_FILE", "SUBJECT_PROCESS"),
        )
        self.assertEqual(event["src_attribute"]["path"], "/tmp/a")
        self.assertEqual(event["dst_attribute"]["exec"], "cat")
        self.assertEqual(event["event_label"], 1)
        self.assertEqual(event["src_label"], 1)
        self.assertEqual(event["dst_label"], 0)
        self.assertEqual(event["attack_id"], "attack-a")
        self.assertEqual(event["timestamp"], 2.0)

    def test_write_edge_keeps_subject_direction(self):
        adapter = CDM18Adapter()
        adapter.consume(_subject())
        adapter.consume(_file())
        event = adapter.consume(_event("EVENT_WRITE"))[0]
        self.assertEqual((event["src"], event["dst"]), ("S1", "F1"))

    def test_ground_truth_directory_and_header_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "attack_one.csv"
            second = Path(directory) / "attack_two.csv"
            first.write_text("uuid,description\nf1,file\n", encoding="utf-8")
            second.write_text("F1,duplicate\nS1,subject\n", encoding="utf-8")
            labels = load_ground_truth_nodes([directory])

        self.assertEqual(labels["F1"], ("attack_one", "attack_two"))
        self.assertEqual(labels["S1"], ("attack_two",))

    def test_plain_conversion_is_canonical_and_respects_event_limit(self):
        records = [_subject(), _file(), _event(), _event("EVENT_WRITE", 3_000_000_000)]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "cdm.json"
            output = Path(directory) / "events.jsonl"
            source.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            stats = convert_cdm18([str(source)], str(output), max_events=1)
            report = validate_jsonl(str(output))

        self.assertEqual(stats.events_written, 1)
        self.assertEqual(stats.node_records, 2)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.valid_records, 1)

    def test_tar_gz_input_is_streamed_without_extraction(self):
        payload = "\n".join(
            json.dumps(record) for record in (_subject(), _file(), _event())
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "cdm.tar.gz"
            output = Path(directory) / "events.jsonl"
            with tarfile.open(str(archive_path), "w:gz") as archive:
                info = tarfile.TarInfo("part-0.json")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            stats = convert_cdm18([str(archive_path)], str(output))
            converted = json.loads(output.read_text(encoding="utf-8").strip())

        self.assertEqual(stats.input_records, 3)
        self.assertEqual(stats.events_written, 1)
        self.assertEqual(converted["event_type"], "EVENT_READ")


if __name__ == "__main__":
    unittest.main()
