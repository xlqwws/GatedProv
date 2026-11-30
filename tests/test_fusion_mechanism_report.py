import csv
import tempfile
import unittest
from pathlib import Path

from experiments.build_fusion_mechanism_report import main


class FusionMechanismReportTests(unittest.TestCase):
    def test_presentation_tables_exclude_mha_but_sources_remain_intact(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        source = repository / "results" / "continual"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for name in (
                "formal_fusion_baselines.csv",
                "intervention_ablation_results.csv",
                "gate_drift_reliability_results.csv",
            ):
                (target / name).write_bytes((source / name).read_bytes())

            self.assertEqual(main(["--results-dir", str(target)]), 0)

            for name in (
                "fusion_baselines_main.csv",
                "mechanism_ablation_main.csv",
                "gate_drift_mechanism_main.csv",
            ):
                text = (target / name).read_text(encoding="utf-8").lower()
                self.assertNotIn("standard mha", text)
                self.assertNotIn("standard_mha", text)

            with (target / "formal_fusion_baselines.csv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                methods = {row["method"] for row in csv.DictReader(stream)}
            self.assertIn("Standard MHA", methods)


if __name__ == "__main__":
    unittest.main()
