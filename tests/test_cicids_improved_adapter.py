from pathlib import Path

import pandas as pd
import torch

from data.cicids_improved_adapter import DAY_FILES, load_cicids_improved_split


def _write_day(path: Path, day_index: int) -> None:
    rows = []
    for index in range(100):
        attack = index >= 40
        rows.append(
            {
                "id": index + 1,
                "Flow ID": "flow-%d-%d" % (day_index, index),
                "Src IP": "192.168.10.%d" % (2 + index % 3),
                "Src Port": 10000 + index,
                "Dst IP": "10.0.%d.%d" % (day_index, 2 + index % 5),
                "Dst Port": 80 if not attack else 1000 + index,
                "Protocol": 6,
                "Timestamp": "%02d:%.1f" % (index % 60, index / 10.0),
                "Flow Duration": 10 + 100 * int(attack),
                "Total Fwd Packets": 2 + 4 * int(attack),
                "Label": "BENIGN" if not attack else "Attack",
                "Attempted Category": -1,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_connection_aware_blocked_split(tmp_path: Path) -> None:
    for day_index, filename in enumerate(DAY_FILES):
        _write_day(tmp_path / filename, day_index)
    split = load_cicids_improved_split(str(tmp_path))
    assert [sum(item.num_edges for item in values) for values in (
        split.fit, split.validation, split.test
    )] == [300, 100, 100]
    assert split.feature_dim > 10
    assert split.num_edge_types == 32
    for values in (split.fit, split.validation, split.test):
        for window in values:
            assert torch.all(window.timestamp[1:] >= window.timestamp[:-1])
            assert window.global_src.max() < 64
            assert window.class_counts is not None
            assert window.class_counts.shape[1] == 3
