import json
import tempfile
import unittest
from pathlib import Path

from data.external_sort import stable_sort_jsonl


class ExternalSortTests(unittest.TestCase):
    def test_stable_bounded_merge_removes_inversions(self):
        records = [
            {"timestamp": 3.0, "id": "last"},
            {"timestamp": 1.0, "id": "first-a"},
            {"timestamp": 2.0, "id": "middle"},
            {"timestamp": 1.0, "id": "first-b"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            destination = Path(directory) / "sorted.jsonl"
            source.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            stats = stable_sort_jsonl(
                str(source), str(destination), chunk_events=2
            )
            sorted_records = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(stats.records, 4)
        self.assertEqual(stats.chunks, 2)
        self.assertEqual(stats.input_timestamp_inversions, 2)
        self.assertEqual(stats.output_timestamp_inversions, 0)
        self.assertEqual(
            [record["id"] for record in sorted_records],
            ["first-a", "first-b", "middle", "last"],
        )

    def test_refuses_same_input_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text('{"timestamp": 1}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must differ"):
                stable_sort_jsonl(str(path), str(path))


if __name__ == "__main__":
    unittest.main()
