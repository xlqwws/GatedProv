import json
import tempfile
import unittest
from pathlib import Path

import torch

from data import (
    AttributeTokenizer,
    AuditEventParser,
    TemporalSplitConfig,
    build_phases,
)


def _record(
    src,
    dst,
    timestamp,
    label=0,
    src_type="process",
    dst_type="file",
    event_type="write",
    command="echo test",
):
    return {
        "src": src,
        "dst": dst,
        "src_type": src_type,
        "dst_type": dst_type,
        "event_type": event_type,
        "timestamp": timestamp,
        "src_attribute": {"command_line": command},
        "dst_attribute": {"path": "/tmp/output"},
        "event_label": label,
    }


class AuditEventParserTests(unittest.TestCase):
    def test_parse_records_uses_stable_timestamp_order(self):
        parser = AuditEventParser(
            tokenizer=AttributeTokenizer(max_length=8, min_frequency=1)
        )
        events = parser.parse_records(
            [
                _record("p2", "f2", 2.0),
                _record("p0", "f0", 1.0),
                _record("p1", "f1", 1.0),
            ]
        )

        self.assertEqual([event.src for event in events], ["p0", "p1", "p2"])
        self.assertEqual(
            [event.original_event_id for event in events], [1, 2, 0]
        )

    def test_future_features_map_to_unknown_after_vocabulary_freeze(self):
        parser = AuditEventParser(
            tokenizer=AttributeTokenizer(max_length=8, min_frequency=1)
        )
        train = parser.parse_records([_record("p0", "f0", 0.0)])
        parser.fit_feature_vocabulary(train)
        future = parser.parse_records(
            [
                _record(
                    "socket0",
                    "secret0",
                    1.0,
                    src_type="future_socket_type",
                    dst_type="future_secret_type",
                    event_type="future_event",
                    command="never_seen_token",
                )
            ]
        )
        batch = parser.collate_events(future)

        self.assertEqual(batch.src_type.tolist(), [0])
        self.assertEqual(batch.dst_type.tolist(), [0])
        self.assertEqual(batch.edge_type.tolist(), [0])
        self.assertIn(AttributeTokenizer.UNK_ID, batch.src_attr_tokens[0].tolist())

    def test_streaming_jsonl_rejects_timestamp_inversion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps(record)
                    for record in (
                        _record("p0", "f0", 2.0),
                        _record("p1", "f1", 1.0),
                    )
                )
                + "\n",
                encoding="utf-8",
            )
            parser = AuditEventParser(
                tokenizer=AttributeTokenizer(max_length=8, min_frequency=1)
            )
            with self.assertRaisesRegex(ValueError, "not chronological"):
                list(parser.iter_jsonl(str(path), require_monotonic=True))


class TemporalSplitTests(unittest.TestCase):
    def _batch(self, records):
        parser = AuditEventParser(
            tokenizer=AttributeTokenizer(max_length=8, min_frequency=1)
        )
        events = parser.parse_records(records)
        parser.fit_feature_vocabulary(events)
        return parser.collate_events(events)

    def test_fixed_count_phases_are_contiguous_and_locally_indexed(self):
        batch = self._batch(
            [
                _record("p2", "f2", 5.0),
                _record("p0", "f0", 1.0),
                _record("p0", "f1", 2.0),
                _record("p1", "f2", 3.0),
                _record("p1", "f3", 4.0),
            ]
        )
        phases = build_phases(
            batch,
            TemporalSplitConfig(
                mode="fixed_event_count",
                events_per_phase=3,
                adaptation_label_ratio=0.34,
            ),
        )

        self.assertEqual([phase.num_events for phase in phases], [3, 2])
        self.assertEqual(phases[0].timestamp.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(phases[0].adapt_event_mask.tolist(), [True, False, False])
        self.assertEqual(phases[0].eval_event_mask.tolist(), [False, True, True])
        self.assertLess(int(phases[0].edge_index.max().item()), phases[0].num_nodes)

    def test_adaptation_label_does_not_include_future_attack(self):
        batch = self._batch(
            [
                _record("shared_process", "benign_file", 1.0, label=0),
                _record("shared_process", "attack_file", 2.0, label=1),
            ]
        )
        phase = build_phases(
            batch,
            TemporalSplitConfig(
                mode="fixed_event_count",
                events_per_phase=10,
                adaptation_label_ratio=0.5,
            ),
        )[0]
        shared_node = int(phase.src[0].item())

        self.assertTrue(bool(phase.adapt_label_mask[shared_node].item()))
        self.assertEqual(int(phase.adapt_node_label[shared_node].item()), 0)
        self.assertTrue(bool(phase.eval_label_mask[shared_node].item()))
        self.assertEqual(int(phase.eval_node_label[shared_node].item()), 1)
        self.assertEqual(int(phase.node_label[shared_node].item()), 1)

    def test_endpoint_labels_do_not_contaminate_benign_neighbor(self):
        record = _record("malicious_process", "benign_file", 1.0, label=1)
        record["src_label"] = 1
        record["dst_label"] = 0
        phase = build_phases(
            self._batch([record]),
            TemporalSplitConfig(events_per_phase=10, adaptation_label_ratio=0.0),
        )[0]
        source = int(phase.src[0].item())
        destination = int(phase.dst[0].item())

        self.assertEqual(int(phase.node_label[source].item()), 1)
        self.assertEqual(int(phase.node_label[destination].item()), 0)
        self.assertTrue(bool(phase.label_mask[source].item()))
        self.assertTrue(bool(phase.label_mask[destination].item()))

    def test_time_window_split_preserves_boundaries(self):
        batch = self._batch(
            [
                _record("p0", "f0", 10.0),
                _record("p1", "f1", 14.9),
                _record("p2", "f2", 15.0),
                _record("p3", "f3", 25.1),
            ]
        )
        phases = build_phases(
            batch,
            TemporalSplitConfig(
                mode="fixed_time_window",
                events_per_phase=None,
                time_window_seconds=5.0,
                adaptation_label_ratio=0.0,
            ),
        )

        self.assertEqual([phase.timestamp.tolist() for phase in phases], [
            [10.0, 14.9],
            [15.0],
            [25.1],
        ])
        self.assertTrue(all(torch.all(phase.eval_event_mask).item() for phase in phases))


if __name__ == "__main__":
    unittest.main()
