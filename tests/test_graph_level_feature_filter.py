import unittest

import pandas as pd

from experiments.run_graph_level_external import _feature_groups


class GraphLevelFeatureFilterTests(unittest.TestCase):
    def test_raw_modality_and_object_identifier_shortcuts_are_blocked(self):
        frame = pd.DataFrame(
            {
                "label": [0, 1],
                "node_count": [2.0, 3.0],
                "type_entropy": [0.2, 0.4],
                "semantic_count": [1.0, 2.0],
                "raw_lines": [0.0, 10.0],
                "raw_wget_rate": [0.0, 1.0],
                "log_raw_bytes": [0.0, 8.0],
                "object_id_count": [0.0, 4.0],
                "event_6c030cd5b60aa9b921d1a25bf955659f_rate": [0.0, 1.0],
            }
        )
        groups = _feature_groups(frame)
        selected = set().union(*map(set, groups))

        self.assertEqual(
            selected, {"node_count", "type_entropy", "semantic_count"}
        )


if __name__ == "__main__":
    unittest.main()
