import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import experiments.common as common_module
import yaml

from continual import model_parameter_counts
from experiments.common import (
    DEFAULT_CONFIG_PATH,
    apply_ablation,
    apply_pilot_overrides,
    apply_quick_overrides,
    apply_smoke_overrides,
    build_model,
    execute_variant,
    effective_continual_strategy,
    load_config,
    load_experiment_data,
    persist_results,
    runtime_environment,
    synthetic_records,
    validate_experiment_config,
)
from experiments.run_continual import main as run_continual_main


class ExperimentConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_config(str(DEFAULT_CONFIG_PATH))
        cls.smoke = apply_smoke_overrides(cls.base)
        cls.data = load_experiment_data(cls.smoke)

    def test_default_protocol_has_one_seed_and_required_variants(self):
        validate_experiment_config(self.base, formal=True)
        self.assertEqual(self.base["project"]["seeds"], [13])
        self.assertEqual(
            set(self.base["baselines"]["fusion"]),
            {
                "static_stgan",
                "average",
                "post_softmax_scalar_gate",
                "gatedprov",
            },
        )
        self.assertIn("naive_sequential_ft", self.base["baselines"]["continual"])
        self.assertIn("experience_replay", self.base["baselines"]["continual"])
        self.assertEqual(len(self.base["ablations"]), 9)

    def test_www2027_development_config_enables_optional_optimizations(self):
        optimized = load_config(
            str(Path(DEFAULT_CONFIG_PATH).with_name("gatedprov_www2027_dev.yaml"))
        )
        validate_experiment_config(optimized, formal=True)

        self.assertEqual(optimized["project"]["device"], "cuda")
        self.assertEqual(optimized["loss"]["focal_gamma"], 0.0)
        self.assertTrue(
            optimized["training"]["recalibrate_threshold_on_adaptation"]
        )
        self.assertEqual(
            optimized["training"]["adaptation_threshold_criterion"], "target_far"
        )
        self.assertTrue(optimized["training"]["safe_adaptation"])
        self.assertEqual(optimized["training"]["adaptation_epochs"], 1)
        self.assertGreater(
            optimized["continual"]["prototype_memory"]["contrastive_margin"],
            0.0,
        )

    def test_protocol_rejects_empty_seed_list(self):
        invalid = copy.deepcopy(self.base)
        invalid["project"]["seeds"] = []
        with self.assertRaisesRegex(ValueError, "unique values"):
            validate_experiment_config(invalid, formal=True)

    def test_protocol_rejects_split_without_evaluation_or_anchor(self):
        invalid = copy.deepcopy(self.base)
        invalid["split"]["adaptation_label_ratio"] = 1.0
        with self.assertRaisesRegex(ValueError, "adaptation_label_ratio"):
            validate_experiment_config(invalid)
        invalid = copy.deepcopy(self.base)
        invalid["split"]["phase0"]["train_ratio"] = 0.9
        invalid["split"]["phase0"]["validation_ratio"] = 0.1
        with self.assertRaisesRegex(ValueError, "anchor"):
            validate_experiment_config(invalid)

    def test_smoke_data_has_chronological_phase0_and_continual_phases(self):
        self.assertEqual(len(self.data.continual_phases), 4)
        train_end = float(self.data.phase0_train.timestamp[-1].item())
        validation_start = float(self.data.phase0_validation.timestamp[0].item())
        validation_end = float(self.data.phase0_validation.timestamp[-1].item())
        anchor_start = float(self.data.phase0_anchor.timestamp[0].item())
        self.assertLess(train_end, validation_start)
        self.assertLess(validation_end, anchor_start)
        self.assertTrue(all(
            phase.timestamp.tolist() == sorted(phase.timestamp.tolist())
            for phase in self.data.continual_phases
        ))

    def test_quick_override_keeps_real_dataset_selected(self):
        quick = apply_quick_overrides(self.base)
        self.assertFalse(quick["data"]["synthetic"]["enabled"])
        self.assertEqual(quick["data"]["input_path"], self.base["data"]["input_path"])
        self.assertEqual(quick["project"]["seeds"], [13])
        self.assertEqual(quick["training"]["phase0_epochs"], 1)

    def test_pilot_override_keeps_full_architecture(self):
        pilot = apply_pilot_overrides(self.base)
        self.assertEqual(pilot["project"]["seeds"], [13])
        self.assertEqual(pilot["model"], self.base["model"])
        self.assertEqual(pilot["training"]["phase0_epochs"], 1)
        self.assertEqual(pilot["training"]["adaptation_epochs"], 1)

    def test_phase0_threshold_margin_config_plumbing_defaults_off(self):
        observed = []

        class TrainerStub:
            def __init__(self, *args, config, **kwargs):
                observed.append(config.phase0_threshold_margin_mode)
                self.completed_phase = -1
                self.threshold = 0.5
                self.records = []

            def fit_phase0(self, *args):
                self.completed_phase = 0

            def run_continual_phase(self, phase):
                self.completed_phase = phase.phase_id

        for configured in (None, "logit_midpoint"):
            variant = copy.deepcopy(self.smoke)
            variant["evaluation"].pop(
                "phase0_threshold_margin_mode", None
            )
            if configured is not None:
                variant["evaluation"][
                    "phase0_threshold_margin_mode"
                ] = configured
            with mock.patch.object(
                common_module, "ContinualTrainer", TrainerStub
            ):
                execute_variant(
                    variant,
                    self.data,
                    seed=13,
                    method="gatedprov",
                    strategy="prototype_distill",
                    max_continual_phases=1,
                )

        self.assertEqual(observed, ["none", "logit_midpoint"])

    def test_runtime_environment_records_backend_versions(self):
        environment = runtime_environment()
        self.assertTrue(environment["python"])
        self.assertTrue(environment["torch"])
        self.assertTrue(environment["torch_geometric"])
        self.assertIn("cuda_available", environment)

    def test_all_ablation_configs_build(self):
        for name in self.base["ablations"]:
            variant = apply_ablation(self.smoke, name)
            model = build_model(variant, self.data)
            if name == "no_attribute":
                self.assertIsNone(model.attribute_encoder)
            if name == "no_structure":
                self.assertIsNone(model.structural_encoder)
            if name == "no_causal":
                self.assertIsNone(model.causal_encoder)

    def test_no_prototype_ablation_disables_every_prototype_loss_and_adapter(self):
        variant = apply_ablation(self.smoke, "no_prototype_distillation")
        self.assertEqual(variant["loss"]["lambda_kd"], 0.0)
        self.assertEqual(variant["loss"]["lambda_prototype_rehearsal"], 0.0)
        self.assertFalse(variant["training"]["prototype_adapter_enabled"])

    def test_no_prototype_ablation_only_downgrades_prototype_strategy(self):
        self.assertEqual(
            effective_continual_strategy(
                "prototype_distill", "no_prototype_distillation"
            ),
            "naive_sequential_ft",
        )
        self.assertEqual(
            effective_continual_strategy(
                "frozen", "no_prototype_distillation"
            ),
            "frozen",
        )
        self.assertEqual(
            effective_continual_strategy(
                "experience_replay", "no_prototype_distillation"
            ),
            "experience_replay",
        )

    def test_mha_ablation_only_replaces_score_gating(self):
        variant = apply_ablation(self.smoke, "standard_mha")
        model = build_model(variant, self.data)

        self.assertEqual(variant["model"]["fusion"]["type"], "mha_adaptive_ffn")
        self.assertIsNone(model.fusion.score_gate)
        self.assertTrue(model.fusion.adaptive_feedforward.adaptive)

    def test_average_baseline_does_not_count_unused_gate_parameters(self):
        gated = build_model(self.smoke, self.data)
        average_config = apply_ablation(self.smoke, "full")
        average_config["model"]["fusion"]["type"] = "average"
        average = build_model(average_config, self.data)
        gated_parameters = model_parameter_counts(gated)[1]
        average_parameters = model_parameter_counts(average)[1]

        self.assertLess(average_parameters, gated_parameters)
        self.assertIsNone(average.fusion.score_gate)
        self.assertIsNone(average.fusion.query)

    def test_execute_and_persist_smoke_variant(self):
        artifacts = execute_variant(
            self.smoke,
            self.data,
            seed=13,
            method="gatedprov",
            strategy="prototype_distill",
        )
        self.assertEqual(len(artifacts.records), 12)
        with tempfile.TemporaryDirectory() as directory:
            persist_results(
                artifacts.records,
                self.smoke,
                directory,
                run_metadata={"runner": "unit-test", "fusion_type": "gatedprov"},
            )
            output = Path(directory)
            expected = (
                "phase_metrics.csv",
                "aggregate_mean_std.csv",
                "continual_summary.csv",
                "continual_summary_mean_std.csv",
                "resolved_config.yaml",
                "manifest.json",
            )
            self.assertTrue(all((output / name).is_file() for name in expected))
            with (output / "phase_metrics.csv").open(
                "r", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
        self.assertEqual(len(rows), 12)
        self.assertEqual(manifest["run_metadata"]["runner"], "unit-test")
        self.assertEqual(
            {row["pre_or_post"] for row in rows},
            {"pre_update", "post_update", "anchor"},
        )

    def test_real_jsonl_streaming_is_reentrant_and_executable(self):
        config = apply_quick_overrides(copy.deepcopy(self.base))
        config["split"]["events_per_phase"] = 12
        records = synthetic_records(num_phases=5, events_per_phase=12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            config["data"]["input_path"] = str(path)
            config["data"]["synthetic"]["enabled"] = False
            config["data"]["streaming"]["enabled"] = True
            data = load_experiment_data(config)
            first = list(data.iter_continual_phases())
            second = list(data.iter_continual_phases())
            artifacts = execute_variant(
                config,
                data,
                seed=13,
                method="gatedprov",
                strategy="prototype_distill",
            )
            persist_results(artifacts.records, config, directory)
            manifest = json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8")
            )

        self.assertTrue(data.is_streaming)
        self.assertEqual(data.continual_phases, ())
        self.assertEqual(len(first), 4)
        self.assertEqual(len(second), 4)
        self.assertEqual(len(artifacts.records), 12)
        self.assertEqual(manifest["data_mode"], "streaming")
        self.assertIn("runtime_environment", manifest)
        for left, right in zip(first, second):
            torch.testing.assert_close(left.global_node_ids, right.global_node_ids)
            torch.testing.assert_close(left.timestamp, right.timestamp)

    def test_continual_cli_resumes_completed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = [
                "--smoke",
                "--output-dir",
                directory,
                "--fusion-type",
                "standard_mha",
                "--phase0-threshold-margin-mode",
                "logit_midpoint",
            ]
            self.assertEqual(run_continual_main(arguments), 0)
            checkpoint = Path(directory) / "checkpoints" / "seed_13__prototype_distill.pt"
            self.assertTrue(checkpoint.is_file())
            self.assertFalse((Path(directory) / "run.lock").exists())
            status = json.loads(
                (Path(directory) / "run_status.json").read_text(encoding="utf-8")
            )
            manifest = json.loads(
                (Path(directory) / "manifest.json").read_text(encoding="utf-8")
            )
            resolved = yaml.safe_load(
                (Path(directory) / "resolved_config.yaml").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(status["state"], "completed")
            self.assertIn("input_fingerprint", manifest)
            self.assertEqual(
                manifest["run_metadata"]["fusion_type"], "standard_mha"
            )
            self.assertEqual(
                resolved["model"]["fusion"]["type"], "standard_mha"
            )
            self.assertEqual(
                resolved["evaluation"]["phase0_threshold_margin_mode"],
                "logit_midpoint",
            )
            first_rows = (Path(directory) / "phase_metrics.csv").read_text(
                encoding="utf-8"
            )

            self.assertEqual(run_continual_main(arguments + ["--resume"]), 0)
            resumed_rows = (Path(directory) / "phase_metrics.csv").read_text(
                encoding="utf-8"
            )

        self.assertEqual(first_rows, resumed_rows)


if __name__ == "__main__":
    unittest.main()
