import csv
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from continual import (
    PhaseMetrics,
    adaptation_gain,
    aggregate_continual_summaries,
    aggregate_seed_metrics,
    binary_classification_metrics,
    continual_summary,
    detection_delay_metrics,
    forgetting,
    format_mean_std,
    model_parameter_counts,
    save_aggregate_metrics_csv,
    save_phase_metrics_csv,
    select_validation_threshold,
)


class BinaryMetricTests(unittest.TestCase):
    def test_confusion_metrics_and_far_definition(self):
        metrics = binary_classification_metrics(
            torch.tensor([1, 1, 0, 0]),
            torch.tensor([0.9, 0.2, 0.8, 0.1]),
            threshold=0.5,
        )

        self.assertEqual((metrics.tp, metrics.fp, metrics.tn, metrics.fn), (1, 1, 1, 1))
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1, 0.5)
        self.assertEqual(metrics.far, 0.5)
        self.assertEqual(metrics.mcc, 0.0)
        self.assertAlmostEqual(metrics.auprc, 5.0 / 6.0)
        self.assertAlmostEqual(metrics.brier, 0.325)
        self.assertGreater(metrics.ece, 0.0)
        self.assertGreater(metrics.nll, 0.0)

    def test_auprc_is_tie_order_invariant_and_calibration_is_exact(self):
        first = binary_classification_metrics(
            torch.tensor([1, 0, 1, 0]),
            torch.tensor([0.8, 0.8, 0.2, 0.2]),
            threshold=0.5,
        )
        second = binary_classification_metrics(
            torch.tensor([0, 1, 0, 1]),
            torch.tensor([0.8, 0.8, 0.2, 0.2]),
            threshold=0.5,
        )
        perfect = binary_classification_metrics(
            torch.tensor([0, 1]), torch.tensor([0.0, 1.0]), threshold=0.5
        )

        self.assertAlmostEqual(first.auprc, second.auprc)
        self.assertAlmostEqual(first.auprc, 0.5)
        self.assertAlmostEqual(perfect.auprc, 1.0)
        self.assertAlmostEqual(perfect.ece, 0.0)
        self.assertAlmostEqual(perfect.brier, 0.0)
        self.assertAlmostEqual(perfect.nll, 0.0)

    def test_zero_denominators_are_defined_as_zero(self):
        metrics = binary_classification_metrics(
            torch.tensor([0, 0]), torch.tensor([0.1, 0.2]), threshold=0.9
        )

        self.assertEqual(metrics.precision, 0.0)
        self.assertEqual(metrics.recall, 0.0)
        self.assertEqual(metrics.f1, 0.0)
        self.assertEqual(metrics.mcc, 0.0)
        self.assertEqual(metrics.far, 0.0)

    def test_validation_threshold_supports_max_f1_and_target_far(self):
        target = torch.tensor([1, 0, 1, 0])
        score = torch.tensor([0.9, 0.8, 0.4, 0.1])
        f1_threshold, f1_metrics = select_validation_threshold(
            target, score, criterion="max_f1"
        )
        far_threshold, far_metrics = select_validation_threshold(
            target, score, criterion="target_far", target_far=0.0
        )

        self.assertAlmostEqual(f1_threshold, 0.4, places=6)
        self.assertAlmostEqual(f1_metrics.f1, 0.8, places=6)
        self.assertAlmostEqual(far_threshold, 0.9, places=6)
        self.assertEqual(far_metrics.far, 0.0)
        self.assertEqual(far_metrics.recall, 0.5)

    def test_validation_threshold_midpoints_preserve_selected_classification(self):
        target = torch.tensor([1, 0, 1, 0])
        score = torch.tensor([0.9, 0.8, 0.4, 0.1])
        boundary, boundary_metrics = select_validation_threshold(target, score)
        probability, probability_metrics = select_validation_threshold(
            target, score, margin_mode="probability_midpoint"
        )
        logit, logit_metrics = select_validation_threshold(
            target, score, margin_mode="logit_midpoint"
        )

        self.assertAlmostEqual(boundary, 0.4, places=6)
        self.assertAlmostEqual(probability, 0.25, places=6)
        self.assertAlmostEqual(logit, 0.213939, places=6)
        expected = (
            boundary_metrics.tp,
            boundary_metrics.fp,
            boundary_metrics.tn,
            boundary_metrics.fn,
        )
        for metrics in (probability_metrics, logit_metrics):
            self.assertEqual(
                (metrics.tp, metrics.fp, metrics.tn, metrics.fn), expected
            )
            self.assertEqual(metrics.f1, boundary_metrics.f1)
            self.assertEqual(metrics.mcc, boundary_metrics.mcc)
            self.assertEqual(metrics.far, boundary_metrics.far)

    def test_logit_midpoint_handles_probability_endpoints_and_degenerate_cuts(self):
        endpoint, endpoint_metrics = select_validation_threshold(
            torch.tensor([1, 0]),
            torch.tensor([1.0, 0.0]),
            margin_mode="logit_midpoint",
        )
        all_included, _ = select_validation_threshold(
            torch.tensor([1, 1]),
            torch.tensor([0.7, 0.2]),
            margin_mode="logit_midpoint",
        )
        none_included, _ = select_validation_threshold(
            torch.tensor([0, 0]),
            torch.tensor([0.7, 0.2]),
            margin_mode="logit_midpoint",
        )

        self.assertEqual(endpoint, 0.5)
        self.assertEqual((endpoint_metrics.tp, endpoint_metrics.tn), (1, 1))
        self.assertAlmostEqual(all_included, 0.2, places=6)
        self.assertGreater(
            none_included,
            float(torch.tensor([0.7, 0.2]).max().item()),
        )

    def test_validation_threshold_rejects_unknown_margin_mode(self):
        with self.assertRaisesRegex(ValueError, "margin_mode"):
            select_validation_threshold(
                torch.tensor([0, 1]),
                torch.tensor([0.1, 0.9]),
                margin_mode="adaptive",
            )


class ContinualMetricTests(unittest.TestCase):
    def test_detection_delay_reports_detected_and_missed_attacks(self):
        output = detection_delay_metrics(
            attack_id=["attack-a", "attack-a", "attack-b", "attack-b", None],
            timestamp=torch.tensor([0.0, 2.0, 1.0, 5.0, 6.0]),
            target=torch.tensor([1, 1, 1, 0, 0]),
            score=torch.tensor([0.1, 0.9, 0.2, 0.3, 1.0]),
            threshold=0.5,
        )

        self.assertEqual(output.detected_attacks, 1)
        self.assertEqual(output.missed_attacks, 1)
        self.assertEqual(output.detection_rate, 0.5)
        self.assertEqual(output.mean_delay, 2.0)
        self.assertEqual(output.per_attack_delay["attack-a"], 2.0)
        self.assertIsNone(output.per_attack_delay["attack-b"])
        self.assertEqual(output.restricted_mean_delay, 3.0)

    def test_continual_summary_gain_and_forgetting(self):
        gains = [adaptation_gain(0.45, 0.50), adaptation_gain(0.60, 0.70)]
        forgetting_values = [forgetting(0.9, 0.8), forgetting(0.9, 0.7)]
        summary = continual_summary(
            post_update_f1=[0.5, 0.7],
            forgetting_values=forgetting_values,
            adaptation_gains=gains,
            post_update_auprc=[0.6, 0.8],
            post_update_ece=[0.2, 0.1],
            post_update_brier=[0.3, 0.2],
            post_update_nll=[0.7, 0.5],
        )

        self.assertAlmostEqual(summary.average_continual_f1, 0.6)
        self.assertEqual(summary.worst_phase_f1, 0.5)
        self.assertAlmostEqual(summary.final_forgetting, 0.2)
        self.assertAlmostEqual(summary.average_forgetting, 0.15)
        self.assertAlmostEqual(summary.average_adaptation_gain, 0.075)
        self.assertAlmostEqual(summary.average_continual_auprc, 0.7)
        self.assertAlmostEqual(summary.worst_phase_auprc, 0.6)
        self.assertAlmostEqual(summary.average_ece, 0.15)
        self.assertAlmostEqual(summary.average_brier, 0.25)
        self.assertAlmostEqual(summary.average_nll, 0.6)


class MetricPersistenceTests(unittest.TestCase):
    @staticmethod
    def _record(seed, f1):
        return PhaseMetrics(
            seed=seed,
            method="gatedprov",
            strategy="prototype_distill",
            ablation="full",
            phase=1,
            split="evaluation",
            pre_or_post="post_update",
            precision=f1,
            recall=f1,
            f1=f1,
            mcc=f1,
            far=1.0 - f1,
            adaptation_gain=0.1,
            forgetting=0.2,
            trainable_parameters=10,
            total_parameters=12,
        )

    def test_phase_csv_and_sample_std_aggregation(self):
        records = [self._record(1, 0.6), self._record(2, 0.8)]
        aggregate = aggregate_seed_metrics(records)

        self.assertEqual(len(aggregate), 1)
        self.assertEqual(aggregate[0]["num_seeds"], 2)
        self.assertAlmostEqual(aggregate[0]["f1_mean"], 0.7)
        self.assertAlmostEqual(
            aggregate[0]["f1_std"], math.sqrt(0.02), places=7
        )
        self.assertEqual(
            aggregate[0]["f1_mean_std"],
            format_mean_std(0.7, math.sqrt(0.02)),
        )

        with tempfile.TemporaryDirectory() as directory:
            phase_path = Path(directory) / "phase_metrics.csv"
            summary_path = Path(directory) / "aggregate.csv"
            save_phase_metrics_csv(records, str(phase_path))
            save_aggregate_metrics_csv(aggregate, str(summary_path))
            with phase_path.open("r", encoding="utf-8") as stream:
                phase_rows = list(csv.DictReader(stream))
            with summary_path.open("r", encoding="utf-8") as stream:
                summary_rows = list(csv.DictReader(stream))

        self.assertEqual(len(phase_rows), 2)
        self.assertEqual(phase_rows[0]["pre_or_post"], "post_update")
        self.assertIn("events_per_second", phase_rows[0])
        self.assertIn("auprc", phase_rows[0])
        self.assertIn("ece", phase_rows[0])
        self.assertIn("brier", phase_rows[0])
        self.assertIn("nll", phase_rows[0])
        self.assertIn("attention_entropy", phase_rows[0])
        self.assertIn("input_gate_mean", phase_rows[0])
        self.assertEqual(len(summary_rows), 1)
        self.assertIn("f1_mean_std", summary_rows[0])

    def test_model_parameter_counts(self):
        model = nn.Linear(3, 2)
        trainable, total = model_parameter_counts(model)
        self.assertEqual(trainable, 8)
        self.assertEqual(total, 8)
        model.bias.requires_grad_(False)
        trainable, total = model_parameter_counts(model)
        self.assertEqual(trainable, 6)
        self.assertEqual(total, 8)

    def test_continual_summary_aggregation_and_plus_minus_rendering(self):
        summaries = [
            {
                "seed": seed,
                "method": "gatedprov",
                "strategy": "prototype_distill",
                "ablation": "full",
                "average_continual_f1": value,
                "worst_phase_f1": value - 0.1,
                "final_forgetting": 0.1,
                "average_forgetting": 0.05,
                "average_adaptation_gain": 0.02,
                "num_phases": 4,
                "average_continual_auprc": value,
                "worst_phase_auprc": value - 0.1,
                "average_ece": 0.1,
                "average_brier": 0.2,
                "average_nll": 0.3,
            }
            for seed, value in ((1, 0.6), (2, 0.8))
        ]
        rows = aggregate_continual_summaries(summaries)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["num_seeds"], 2)
        self.assertAlmostEqual(rows[0]["average_continual_f1_mean"], 0.7)
        self.assertIn("±", rows[0]["average_continual_f1_mean_std"])
        self.assertEqual(format_mean_std(1.0, 0.0), "1.0000 ± 0.0000")


if __name__ == "__main__":
    unittest.main()
