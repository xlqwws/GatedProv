import unittest

import numpy as np
import pandas as pd
import torch

from experiments.run_gate_drift_stress import _corrupt_view
from experiments.run_graph_level_external import (
    GraphMultiViewDetector,
    _feature_groups,
    _replicate_groups,
)


class GraphLevelExternalTests(unittest.TestCase):
    def test_feature_groups_are_disjoint_and_block_identifiers(self):
        frame = pd.DataFrame(
            {
                "unit_id": ["1", "2"],
                "label": [0, 1],
                "content_hash": [0.1, 0.2],
                "node_a_rate": [0.2, 0.3],
                "edge_count": [3.0, 4.0],
                "event_read_rate": [0.4, 0.5],
            }
        )
        attribute, structure, causal = _feature_groups(frame)
        self.assertEqual(attribute, ["node_a_rate"])
        self.assertEqual(structure, ["edge_count"])
        self.assertEqual(causal, ["event_read_rate"])
        self.assertFalse(set(attribute) & set(structure))
        self.assertFalse(set(attribute) & set(causal))
        self.assertFalse(set(structure) & set(causal))

    def test_graph_fusions_return_one_logit_per_graph(self):
        inputs = [torch.randn(7, size) for size in (3, 4, 5)]
        for fusion in ("gatedprov", "standard_mha", "average"):
            model = GraphMultiViewDetector((3, 4, 5), fusion, dimension=16)
            self.assertEqual(tuple(model(inputs).shape), (7,))

    def test_streamspot_replicates_group_ids_one_hundred_apart(self):
        frame = pd.DataFrame({"unit_id": [0, 100, 7, 307]})
        groups, definition = _replicate_groups("StreamSpot", frame)

        np.testing.assert_array_equal(groups, np.array([0, 0, 7, 7]))
        self.assertIn("modulo 100", definition)

    def test_unicorn_replicates_group_attack_modes_with_benign(self):
        frame = pd.DataFrame(
            {
                "sample_key": [
                    "wget-3", "attack-baseline-3", "attack-interval-3", "wget-9"
                ]
            }
        )
        groups, definition = _replicate_groups("Unicorn-Wget", frame)

        np.testing.assert_array_equal(groups, np.array([3, 3, 3, 9]))
        self.assertIn("suffix", definition)

    def test_view_corruption_is_deterministic_and_distribution_preserving(self):
        views = torch.arange(8 * 3 * 4, dtype=torch.float32).view(8, 3, 4)
        first = _corrupt_view(views, 1, 0.5, 13)
        second = _corrupt_view(views, 1, 0.5, 13)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first[:, 0], views[:, 0]))
        self.assertTrue(torch.equal(first[:, 2], views[:, 2]))
        original_rows = sorted(map(tuple, views[:, 1].tolist()))
        corrupted_rows = sorted(map(tuple, first[:, 1].tolist()))
        self.assertEqual(original_rows, corrupted_rows)


if __name__ == "__main__":
    unittest.main()
