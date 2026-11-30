import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch
import continual.trainer as trainer_module

from continual import (
    BinaryMetrics,
    ContinualTrainer,
    ContinualTrainerConfig,
    ExperienceReplayBuffer,
    PrototypeMemory,
    PrototypeMemoryConfig,
)
from data import (
    AttributeTokenizer,
    AuditEventParser,
    TemporalSplitConfig,
    build_phases,
    select_phase_events,
)
from models import (
    AttributeEncoderConfig,
    CausalTGNConfig,
    GatedFusionConfig,
    GatedProv,
    GatedProvConfig,
    GatedProvLoss,
    GatedProvLossConfig,
    StructuralEncoderConfig,
)


class ContinualTrainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        records = []
        for phase in range(5):
            for event in range(4):
                malicious = event in (1, 3)
                records.append(
                    {
                        "src": "p-%d-%d" % (phase, event),
                        "dst": "o-%d-%d" % (phase, event),
                        "src_type": "process",
                        "dst_type": "socket" if malicious else "file",
                        "event_type": "connect" if malicious else "read",
                        "timestamp": float(phase * 10 + event),
                        "src_attribute": {
                            "command": "attack tool" if malicious else "normal tool"
                        },
                        "dst_attribute": {
                            "path": "/secret" if malicious else "/tmp/normal"
                        },
                        "event_label": int(malicious),
                        "attack_id": "attack-%d-%d" % (phase, event)
                        if malicious
                        else None,
                    }
                )
        self.parser = AuditEventParser(
            tokenizer=AttributeTokenizer(max_length=6, min_frequency=1)
        )
        events = self.parser.parse_records(records)
        self.parser.fit_feature_vocabulary(events[:4])
        batch = self.parser.collate_events(events)
        self.phases = build_phases(
            batch,
            TemporalSplitConfig(
                mode="fixed_event_count",
                events_per_phase=4,
                adaptation_label_ratio=0.5,
            ),
        )

    def _model(self, **config_overrides):
        dimension = 8
        return GatedProv(
            GatedProvConfig(
                attribute=AttributeEncoderConfig(
                    num_node_types=len(self.parser.node_types),
                    attribute_vocab_size=len(self.parser.tokenizer),
                    max_length=6,
                    type_embedding_dim=4,
                    token_embedding_dim=8,
                    output_dim=dimension,
                    transformer_layers=1,
                    transformer_heads=2,
                    dropout=0.0,
                ),
                structural=StructuralEncoderConfig(
                    num_node_types=len(self.parser.node_types),
                    num_event_types=len(self.parser.event_types),
                    node_type_embedding_dim=8,
                    edge_type_embedding_dim=8,
                    hidden_dim=8,
                    output_dim=dimension,
                    heads=2,
                    dropout=0.0,
                ),
                causal=CausalTGNConfig(
                    num_node_types=len(self.parser.node_types),
                    num_event_types=len(self.parser.event_types),
                    memory_dim=8,
                    message_dim=8,
                    time_dim=4,
                    event_type_embedding_dim=4,
                    output_dim=dimension,
                    dropout=0.0,
                ),
                fusion=GatedFusionConfig(
                    dimension=dimension,
                    num_views=3,
                    num_heads=2,
                    dropout=0.0,
                    fusion_type="gatedprov",
                    gate_hidden_dim=4,
                ),
                classifier_hidden_dim=6,
                classifier_dropout=0.0,
                **config_overrides,
            )
        )

    @staticmethod
    def _criterion(**config_overrides):
        return GatedProvLoss(
            GatedProvLossConfig(
                lambda_struct=0.1,
                lambda_causal=0.1,
                lambda_attr=0.1,
                lambda_kd=0.2,
                **config_overrides,
            )
        )

    def _trainer(self, strategy="prototype_distill", **config_overrides):
        model = self._model()
        prototype = (
            PrototypeMemory(
                PrototypeMemoryConfig(
                    embedding_dim=8,
                    capacity_per_view=4,
                    num_classes=2,
                )
            )
            if strategy == "prototype_distill"
            else None
        )
        return ContinualTrainer(
            model=model,
            criterion=self._criterion(),
            config=ContinualTrainerConfig(
                fast_lr=1.0e-3,
                phase0_epochs=1,
                adaptation_epochs=1,
                attribute_mask_ratio=0.2,
                structural_mask_ratio=0.25,
                strategy=strategy,
                replay_max_events=4,
                seed=47,
                **config_overrides,
            ),
            prototype_memory=prototype,
            device=torch.device("cpu"),
        )

    def test_adaptation_slice_recomputes_nodes_and_has_no_eval_labels(self):
        full = self.phases[3]
        adaptation = select_phase_events(full, full.adapt_event_mask)

        self.assertIsNotNone(adaptation)
        self.assertEqual(adaptation.num_events, 2)
        self.assertEqual(adaptation.num_nodes, 4)
        self.assertEqual(adaptation.timestamp.tolist(), [30.0, 31.0])
        self.assertEqual(int(adaptation.label_mask.sum().item()), 4)
        self.assertNotIn(33.0, adaptation.timestamp.tolist())

    def test_optimizer_has_disjoint_fast_and_slow_learning_rates(self):
        trainer = self._trainer("naive_sequential_ft")
        groups = {
            group["group_name"]: group for group in trainer.optimizer.param_groups
        }

        self.assertEqual(set(groups), {"fast", "slow"})
        self.assertEqual(groups["fast"]["lr"], 1.0e-3)
        self.assertEqual(groups["slow"]["lr"], 1.0e-4)
        fast_ids = {id(parameter) for parameter in groups["fast"]["params"]}
        slow_ids = {id(parameter) for parameter in groups["slow"]["params"]}
        self.assertFalse(fast_ids & slow_ids)

    def test_adaptation_learning_rates_preserve_ten_to_one_ratio(self):
        trainer = self._trainer(
            "prototype_distill", adaptation_fast_lr=2.0e-4
        )
        trainer._use_adaptation_learning_rates()
        groups = {
            group["group_name"]: group["lr"]
            for group in trainer.optimizer.param_groups
        }

        self.assertEqual(groups["fast"], 2.0e-4)
        self.assertEqual(groups["slow"], 2.0e-5)

    def test_event_auxiliary_labels_are_phase0_train_only(self):
        trainer = self._trainer("prototype_distill")
        before_phase0 = trainer._event_auxiliary_label_mask(self.phases[0])
        self.assertTrue(torch.equal(before_phase0, self.phases[0].event_label >= 0))

        trainer.completed_phase = 0
        after_phase0 = trainer._event_auxiliary_label_mask(self.phases[3])
        self.assertFalse(after_phase0.any().item())

    def test_adaptation_event_supervision_uses_only_visible_endpoint_labels(self):
        phase = self.phases[3]
        train_mask = phase.label_mask.clone()
        held_out_node = phase.src[3]
        train_mask[held_out_node] = False
        train_phase = replace(phase, label_mask=train_mask)

        target, event_mask = (
            ContinualTrainer._adaptation_event_auxiliary_supervision(train_phase)
        )
        expected_target = torch.maximum(
            train_phase.node_label[train_phase.src],
            train_phase.node_label[train_phase.dst],
        )

        torch.testing.assert_close(target, expected_target)
        self.assertFalse(event_mask[3].item())
        self.assertTrue(event_mask[:3].all().item())
        self.assertTrue(
            train_phase.label_mask[train_phase.src[event_mask]].all().item()
        )
        self.assertTrue(
            train_phase.label_mask[train_phase.dst[event_mask]].all().item()
        )

        changed_raw_labels = replace(
            train_phase,
            event_label=1 - train_phase.event_label,
        )
        changed_target, changed_mask = (
            ContinualTrainer._adaptation_event_auxiliary_supervision(
                changed_raw_labels
            )
        )
        torch.testing.assert_close(changed_target, target)
        self.assertTrue(torch.equal(changed_mask, event_mask))

    def test_adaptation_event_supervision_skips_one_class_slice(self):
        phase = self.phases[3]
        benign_events = phase.event_label == 0
        train_mask = torch.zeros_like(phase.label_mask)
        train_mask[phase.src[benign_events]] = True
        train_mask[phase.dst[benign_events]] = True

        _, event_mask = ContinualTrainer._adaptation_event_auxiliary_supervision(
            replace(phase, label_mask=train_mask)
        )

        self.assertFalse(event_mask.any().item())

    def test_adaptation_event_supervision_rejects_unsafe_or_inert_config(self):
        with self.assertRaises(ValueError):
            ContinualTrainerConfig(
                adaptation_event_supervision=True,
                adaptation_use_full_unlabeled_phase=True,
            )

        with self.assertRaises(ValueError):
            ContinualTrainer(
                model=self._model(),
                criterion=self._criterion(lambda_event_detection=0.05),
                config=ContinualTrainerConfig(
                    strategy="naive_sequential_ft",
                    adaptation_event_supervision=True,
                ),
                device=torch.device("cpu"),
            )

        with self.assertRaises(ValueError):
            ContinualTrainer(
                model=self._model(event_auxiliary_head=True),
                criterion=self._criterion(),
                config=ContinualTrainerConfig(
                    strategy="naive_sequential_ft",
                    adaptation_event_supervision=True,
                ),
                device=torch.device("cpu"),
            )

    def test_phase0_validation_can_initialize_prototype_adapter(self):
        trainer = self._trainer(
            "prototype_distill",
            prototype_adapter_enabled=True,
            prototype_adapter_viewwise=True,
            prototype_adapter_selection_metric="auprc",
            prototype_adapter_initialize_on_validation=True,
        )

        with mock.patch.object(
            trainer,
            "_select_prototype_adapter_weights",
            wraps=trainer._select_prototype_adapter_weights,
        ) as selector:
            trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])

        selector.assert_called_once()
        call = selector.call_args
        torch.testing.assert_close(call.args[1], self.phases[1].node_label)
        self.assertTrue(torch.equal(call.args[2], self.phases[1].label_mask))
        self.assertEqual(call.kwargs["selection_threshold"], 0.5)
        self.assertTrue(
            all(torch.isfinite(torch.tensor(trainer.prototype_adapter_weights)))
        )

    def test_validation_prototype_initialization_requires_adapter(self):
        with self.assertRaises(ValueError):
            ContinualTrainerConfig(
                prototype_adapter_enabled=False,
                prototype_adapter_initialize_on_validation=True,
            )

    def test_phase0_threshold_margin_mode_is_validated(self):
        with self.assertRaisesRegex(ValueError, "threshold margin mode"):
            ContinualTrainerConfig(
                phase0_threshold_margin_mode="adaptive"
            )

    def test_phase0_then_continual_phase_records_and_commits_post_state(self):
        trainer = self._trainer("prototype_distill")
        phase0 = trainer.fit_phase0(
            self.phases[0], self.phases[1], self.phases[2]
        )
        result = trainer.run_continual_phase(self.phases[3])

        self.assertTrue(0.0 <= phase0.threshold <= 1.0)
        self.assertEqual(len(result.records), 3)
        self.assertEqual(
            [record.pre_or_post for record in result.records],
            ["pre_update", "post_update", "anchor"],
        )
        torch.testing.assert_close(
            trainer.online_state.memory,
            result.post_update.output.temporal_state.memory,
        )
        self.assertEqual(len(trainer.records), 3)
        self.assertGreater(result.end_to_end_events_per_second, 0.0)
        self.assertGreater(result.records[1].end_to_end_events_per_second, 0.0)
        self.assertGreaterEqual(result.gpu_peak_mb, 0.0)
        post_record = result.records[1]
        self.assertTrue(
            torch.isnan(torch.tensor(post_record.detection_delay))
        )
        self.assertTrue(0.0 <= post_record.detection_miss_rate <= 1.0)
        self.assertTrue(0.0 <= post_record.attention_entropy <= 1.0)
        self.assertAlmostEqual(
            post_record.attention_to_attribute
            + post_record.attention_to_structure
            + post_record.attention_to_causal,
            1.0,
            places=5,
        )
        for gate in (
            post_record.input_gate_mean,
            post_record.memory_gate_mean,
            post_record.output_gate_mean,
            post_record.ffn_input_gate_mean,
            post_record.ffn_memory_gate_mean,
            post_record.ffn_output_gate_mean,
        ):
            self.assertTrue(0.0 <= gate <= 1.0)
        self.assertTrue(all(bank.size > 0 for bank in trainer.prototype_memory.banks.values()))

    def test_prototype_support_grows_only_after_adaptation(self):
        trainer = self._trainer("prototype_distill")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        before = {
            name: int(bank.counts.sum().item())
            for name, bank in trainer.prototype_memory.banks.items()
        }
        trainer.run_continual_phase(self.phases[3])
        after = {
            name: int(bank.counts.sum().item())
            for name, bank in trainer.prototype_memory.banks.items()
        }

        self.assertTrue(all(after[name] > before[name] for name in before))

    def test_adaptation_threshold_recalibration_preserves_anchor_threshold(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            recalibrate_threshold_on_adaptation=True,
            threshold_ema=0.0,
            threshold_min_positives=1,
        )
        phase0 = trainer.fit_phase0(
            self.phases[0], self.phases[1], self.phases[2]
        )
        trainer.run_continual_phase(self.phases[3])

        self.assertEqual(trainer.initial_threshold, phase0.threshold)
        self.assertIsNotNone(trainer.threshold)
        self.assertTrue(0.0 <= trainer.threshold <= 1.0)

    def test_threshold_margin_mode_is_used_only_for_phase0(self):
        trainer = self._trainer(
            "prototype_distill",
            phase0_threshold_margin_mode="logit_midpoint",
            safe_adaptation=True,
            recalibrate_threshold_on_adaptation=True,
            threshold_ema=0.0,
            threshold_min_positives=1,
        )
        original_threshold = trainer_module.select_validation_threshold
        with mock.patch.object(
            trainer_module,
            "select_validation_threshold",
            wraps=original_threshold,
        ) as selector:
            trainer.fit_phase0(
                self.phases[0], self.phases[1], self.phases[2]
            )
            trainer.run_continual_phase(self.phases[3])

        self.assertGreaterEqual(selector.call_count, 2)
        self.assertEqual(
            selector.call_args_list[0].kwargs["margin_mode"],
            "logit_midpoint",
        )
        for call in selector.call_args_list[1:]:
            self.assertNotIn("margin_mode", call.kwargs)

    def test_threshold_and_prototype_adapter_can_update_sequentially(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            recalibrate_threshold_on_adaptation=True,
            threshold_ema=0.0,
            threshold_min_positives=1,
            prototype_adapter_enabled=True,
            prototype_adapter_allow_saturated_guard=True,
        )
        phase0 = trainer.fit_phase0(
            self.phases[0], self.phases[1], self.phases[2]
        )
        result = trainer.run_continual_phase(self.phases[3])

        post = next(
            record for record in result.records
            if record.pre_or_post == "post_update"
        )
        self.assertEqual(trainer.initial_threshold, phase0.threshold)
        self.assertTrue(0.0 <= trainer.threshold <= 1.0)
        self.assertTrue(0.0 <= post.threshold_after <= 1.0)
        self.assertFalse(torch.isnan(torch.tensor(post.threshold_candidate)))
        self.assertFalse(
            torch.isnan(torch.tensor(post.prototype_adapter_weight_candidate))
        )
        self.assertFalse(
            torch.isnan(torch.tensor(post.prototype_adapter_update_accepted))
        )
        self.assertTrue(
            torch.isnan(torch.tensor(post.prototype_adapter_anchor_f1_before))
        )
        self.assertTrue(
            torch.isnan(torch.tensor(post.prototype_adapter_anchor_f1_after))
        )

    def test_threshold_fit_runs_after_prototype_memory_update(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            recalibrate_threshold_on_adaptation=True,
            threshold_ema=0.0,
            threshold_min_positives=1,
            prototype_adapter_enabled=True,
            prototype_adapter_allow_saturated_guard=True,
        )
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        order = []
        original_update = trainer.prototype_memory.update
        original_threshold = trainer_module.select_validation_threshold

        def traced_update(*args, **kwargs):
            order.append("prototype_update")
            return original_update(*args, **kwargs)

        def traced_threshold(*args, **kwargs):
            order.append("threshold_fit")
            return original_threshold(*args, **kwargs)

        with mock.patch.object(
            trainer.prototype_memory, "update", side_effect=traced_update
        ), mock.patch.object(
            trainer_module,
            "select_validation_threshold",
            side_effect=traced_threshold,
        ):
            trainer.run_continual_phase(self.phases[3])

        self.assertIn("prototype_update", order)
        self.assertIn("threshold_fit", order)
        self.assertLess(
            order.index("prototype_update"), order.index("threshold_fit")
        )

    def test_safe_adaptation_guard_is_disjoint_and_class_balanced(self):
        trainer = self._trainer("prototype_distill", safe_adaptation=True)
        adaptation = select_phase_events(
            self.phases[3], self.phases[3].adapt_event_mask
        )
        train_phase, guard_mask = trainer._split_adaptation_guard(adaptation)

        self.assertIsNotNone(train_phase)
        self.assertIsNotNone(guard_mask)
        self.assertFalse(torch.any(train_phase.label_mask & guard_mask).item())
        self.assertTrue(
            torch.equal(train_phase.label_mask | guard_mask, adaptation.label_mask)
        )
        self.assertEqual(
            set(adaptation.node_label[guard_mask].tolist()), {0, 1}
        )

    def test_full_unlabeled_adaptation_exposes_only_prefix_labels(self):
        phase = self.phases[3]
        adaptation = select_phase_events(phase, phase.adapt_event_mask)
        trainer = self._trainer("prototype_distill", safe_adaptation=True)
        train_phase, _ = trainer._split_adaptation_guard(adaptation)
        full = trainer._full_unlabeled_adaptation_phase(phase, train_phase)

        self.assertEqual(full.num_events, phase.num_events)
        self.assertEqual(
            int(full.label_mask.sum().item()),
            int(train_phase.label_mask.sum().item()),
        )
        visible = {
            int(node_id): int(label)
            for node_id, label, keep in zip(
                train_phase.global_node_ids.tolist(),
                train_phase.node_label.tolist(),
                train_phase.label_mask.tolist(),
            )
            if keep
        }
        observed = {
            int(node_id): int(label)
            for node_id, label, keep in zip(
                full.global_node_ids.tolist(),
                full.node_label.tolist(),
                full.label_mask.tolist(),
            )
            if keep
        }
        self.assertEqual(observed, visible)

    def test_safe_adaptation_rejects_f1_drop_or_far_increase(self):
        trainer = self._trainer("prototype_distill", safe_adaptation=True)
        common = dict(tp=8, fp=1, tn=99, fn=2, threshold=0.5, support=110)
        before = BinaryMetrics(
            precision=0.8, recall=0.8, f1=0.8, mcc=0.7, far=0.01, **common
        )
        worse_f1 = BinaryMetrics(
            precision=1.0, recall=0.5, f1=0.7, mcc=0.6, far=0.0, **common
        )
        worse_far = BinaryMetrics(
            precision=0.9, recall=0.9, f1=0.9, mcc=0.8, far=0.02, **common
        )
        better = BinaryMetrics(
            precision=0.9, recall=0.9, f1=0.9, mcc=0.8, far=0.01, **common
        )

        target = torch.tensor([0, 1])
        baseline_probability = torch.tensor([0.2, 0.8])
        improved_probability = torch.tensor([0.1, 0.9])

        self.assertFalse(
            trainer._guard_accepts(
                before,
                worse_f1,
                target,
                baseline_probability,
                improved_probability,
            )
        )
        self.assertFalse(
            trainer._guard_accepts(
                before,
                worse_far,
                target,
                baseline_probability,
                improved_probability,
            )
        )
        self.assertTrue(
            trainer._guard_accepts(
                before,
                better,
                target,
                baseline_probability,
                improved_probability,
            )
        )

    def test_safe_threshold_requires_f1_gain_without_far_increase(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            recalibrate_threshold_on_adaptation=True,
            threshold_guard_min_f1_gain=0.01,
        )
        common = dict(tp=8, fp=1, tn=99, fn=2, threshold=0.5, support=110)
        before = BinaryMetrics(
            precision=0.8, recall=0.8, f1=0.8, mcc=0.7, far=0.01, **common
        )
        equal = BinaryMetrics(
            precision=0.8, recall=0.8, f1=0.8, mcc=0.7, far=0.01, **common
        )
        improved = BinaryMetrics(
            precision=0.9, recall=0.9, f1=0.9, mcc=0.8, far=0.01, **common
        )
        higher_far = BinaryMetrics(
            precision=0.9, recall=0.9, f1=0.9, mcc=0.8, far=0.02, **common
        )

        self.assertFalse(trainer._threshold_guard_accepts(before, equal))
        self.assertTrue(trainer._threshold_guard_accepts(before, improved))
        self.assertFalse(trainer._threshold_guard_accepts(before, higher_far))

    def test_backtracking_guard_requires_loss_and_ranking_safety(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            adaptation_backtracking_enabled=True,
            adaptation_backtracking_min_relative_loss_improvement=0.01,
        )
        common = dict(tp=0, fp=0, tn=20, fn=1, threshold=0.5, support=21)
        before = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.0,
            auprc=0.40, **common
        )
        safe = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.0,
            auprc=0.42, **common
        )
        worse_ranking = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.0,
            auprc=0.39, **common
        )
        worse_far = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.01,
            auprc=0.42, **common
        )

        self.assertTrue(
            trainer._backtracking_guard_accepts(before, safe, 1.0, 0.98)
        )
        self.assertFalse(
            trainer._backtracking_guard_accepts(
                before, worse_ranking, 1.0, 0.98
            )
        )
        self.assertFalse(
            trainer._backtracking_guard_accepts(before, worse_far, 1.0, 0.98)
        )
        self.assertFalse(
            trainer._backtracking_guard_accepts(before, safe, 1.0, 0.995)
        )

    def test_backtracking_scales_must_be_unique_and_increasing(self):
        with self.assertRaises(ValueError):
            ContinualTrainerConfig(
                adaptation_backtracking_scales=(0.5, 0.25, 1.0)
            )

    def test_prototype_trust_region_requires_each_class_to_improve(self):
        trainer = self._trainer(
            "prototype_distill",
            prototype_adapter_optimizer="trust_region",
        )
        common = dict(tp=0, fp=0, tn=20, fn=1, threshold=0.5, support=21)
        before = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.0,
            auprc=0.40, **common
        )
        after = BinaryMetrics(
            precision=0.0, recall=0.0, f1=0.0, mcc=0.0, far=0.0,
            auprc=0.41, **common
        )

        self.assertTrue(
            trainer._prototype_trust_region_accepts(
                before, after, (0.2, 1.0), (0.19, 0.95)
            )
        )
        self.assertFalse(
            trainer._prototype_trust_region_accepts(
                before, after, (0.2, 1.0), (0.21, 0.90)
            )
        )

    def test_residual_only_adaptation_does_not_change_model_parameters(self):
        trainer = self._trainer(
            "prototype_distill",
            safe_adaptation=True,
            adaptation_update_mode="residual_only",
            prototype_adapter_enabled=True,
            prototype_adapter_optimizer="trust_region",
            prototype_adapter_fit_steps=2,
        )
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        before = {
            name: value.detach().clone()
            for name, value in trainer.model.state_dict().items()
        }
        trainer.run_continual_phase(self.phases[3])

        for name, value in trainer.model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_anchor_snapshot_is_not_mutated_by_continual_evaluation(self):
        trainer = self._trainer("naive_sequential_ft")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        before = trainer.anchor_start_state.clone(detach=True)
        trainer.run_continual_phase(self.phases[3])

        torch.testing.assert_close(
            trainer.anchor_start_state.memory, before.memory
        )
        torch.testing.assert_close(
            trainer.anchor_start_state.last_update,
            before.last_update,
            equal_nan=True,
        )

    def test_frozen_strategy_keeps_parameters_and_pre_post_scores(self):
        trainer = self._trainer("frozen")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        before = {
            name: parameter.detach().clone()
            for name, parameter in trainer.model.named_parameters()
        }
        result = trainer.run_continual_phase(self.phases[3])

        for name, parameter in trainer.model.named_parameters():
            torch.testing.assert_close(parameter, before[name])
        torch.testing.assert_close(
            result.pre_update.output.probability,
            result.post_update.output.probability,
        )
        self.assertEqual(result.adaptation_gain, 0.0)

    def test_experience_replay_buffer_respects_event_budget(self):
        buffer = ExperienceReplayBuffer(max_events=3)
        buffer.add(self.phases[0])
        sampled = buffer.sample(torch.device("cpu"))

        self.assertLessEqual(buffer.num_events, 3)
        self.assertIsNotNone(sampled)
        self.assertEqual(sampled.num_events, 3)
        self.assertEqual(sampled.timestamp.tolist(), [1.0, 2.0, 3.0])

    def test_experience_replay_strategy_runs_on_later_phase(self):
        trainer = self._trainer("experience_replay")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        trainer.run_continual_phase(self.phases[3])
        self.assertGreater(trainer.replay_buffer.num_events, 0)
        result = trainer.run_continual_phase(self.phases[4])

        self.assertEqual(result.phase_id, 4)
        self.assertLessEqual(
            trainer.replay_buffer.num_events,
            trainer.config.replay_max_events,
        )
        self.assertEqual(len(trainer.records), 6)

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        torch.manual_seed(101)
        uninterrupted = self._trainer("prototype_distill")
        uninterrupted.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        uninterrupted.run_continual_phase(self.phases[3])
        uninterrupted.run_continual_phase(self.phases[4])

        torch.manual_seed(101)
        interrupted = self._trainer("prototype_distill")
        interrupted.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        interrupted.run_continual_phase(self.phases[3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            interrupted.save_checkpoint(str(path))
            self.assertTrue(path.is_file())
            self.assertFalse((Path(directory) / "trainer.pt.tmp").exists())

            torch.manual_seed(999)
            resumed = self._trainer("prototype_distill")
            completed = resumed.load_checkpoint(str(path), self.phases[2])
            resumed.run_continual_phase(self.phases[4])

        self.assertEqual(completed, 3)
        self.assertEqual(resumed.completed_phase, 4)
        self.assertEqual(len(resumed.records), len(uninterrupted.records))
        for name, parameter in uninterrupted.model.state_dict().items():
            torch.testing.assert_close(parameter, resumed.model.state_dict()[name])
        torch.testing.assert_close(
            uninterrupted.online_state.memory, resumed.online_state.memory
        )
        torch.testing.assert_close(
            uninterrupted.online_state.last_update,
            resumed.online_state.last_update,
            equal_nan=True,
        )
        for name, value in uninterrupted.prototype_memory.state_dict().items():
            torch.testing.assert_close(
                value, resumed.prototype_memory.state_dict()[name]
            )
        for expected, actual in zip(uninterrupted.records, resumed.records):
            self.assertEqual(
                (expected.phase, expected.pre_or_post),
                (actual.phase, actual.pre_or_post),
            )
            self.assertAlmostEqual(expected.f1, actual.f1)
            self.assertAlmostEqual(expected.mcc, actual.mcc)
            self.assertAlmostEqual(expected.far, actual.far)

    def test_checkpoint_restores_prototype_adapter_weight(self):
        trainer = self._trainer(
            "prototype_distill",
            prototype_adapter_enabled=True,
            prototype_adapter_allow_saturated_guard=True,
        )
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        trainer.prototype_adapter_weight = 2.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            trainer.save_checkpoint(str(path))
            restored = self._trainer(
                "prototype_distill",
                prototype_adapter_enabled=True,
                prototype_adapter_allow_saturated_guard=True,
            )
            restored.load_checkpoint(str(path), self.phases[2])

        self.assertEqual(restored.prototype_adapter_weight, 2.0)

    def test_checkpoint_restores_viewwise_prototype_adapter_weights(self):
        trainer = self._trainer(
            "prototype_distill",
            prototype_adapter_enabled=True,
            prototype_adapter_viewwise=True,
        )
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        trainer.prototype_adapter_weights = (0.25, 1.0, 2.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viewwise_adapter.pt"
            trainer.save_checkpoint(str(path))
            restored = self._trainer(
                "prototype_distill",
                prototype_adapter_enabled=True,
                prototype_adapter_viewwise=True,
            )
            restored.load_checkpoint(str(path), self.phases[2])

        self.assertEqual(restored.prototype_adapter_weights, (0.25, 1.0, 2.0))

    def test_checkpoint_restores_validation_temperature(self):
        trainer = self._trainer("prototype_distill")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        trainer.temperature = 3.5
        trainer.calibration_bias = -2.25
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "temperature.pt"
            trainer.save_checkpoint(str(path))
            restored = self._trainer("prototype_distill")
            restored.load_checkpoint(str(path), self.phases[2])

        self.assertEqual(restored.temperature, 3.5)
        self.assertEqual(restored.calibration_bias, -2.25)

    def test_transfer_initialization_loads_only_shared_heads(self):
        source = self._trainer("prototype_distill")
        source.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        with torch.no_grad():
            source.model.classifier[0].weight.fill_(0.75)
            source.model.attribute_encoder.type_embedding.weight.fill_(0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            source.save_checkpoint(str(path))
            target = self._trainer("prototype_distill")
            encoder_before = (
                target.model.attribute_encoder.type_embedding.weight.detach().clone()
            )
            transferred = target.initialize_transfer_from_checkpoint(
                str(path),
                prefixes=("fusion.", "classifier.", "view_classifiers."),
            )

        self.assertIn("classifier.0.weight", transferred)
        torch.testing.assert_close(
            target.model.classifier[0].weight,
            torch.full_like(target.model.classifier[0].weight, 0.75),
        )
        torch.testing.assert_close(
            target.model.attribute_encoder.type_embedding.weight,
            encoder_before,
        )
        self.assertEqual(target.completed_phase, -1)
        self.assertIsNone(target.threshold)

    def test_transfer_initialization_can_load_classifier_without_fusion(self):
        source = self._trainer("prototype_distill")
        source.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        with torch.no_grad():
            source.model.classifier[0].weight.fill_(0.625)
            source.model.fusion.query.weight.fill_(0.375)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            source.save_checkpoint(str(path))
            target = self._trainer("prototype_distill")
            fusion_before = target.model.fusion.query.weight.detach().clone()
            transferred = target.initialize_transfer_from_checkpoint(
                str(path),
                prefixes=("classifier.", "view_classifiers."),
            )

        self.assertIn("classifier.0.weight", transferred)
        self.assertNotIn("fusion.query.weight", transferred)
        torch.testing.assert_close(
            target.model.classifier[0].weight,
            torch.full_like(target.model.classifier[0].weight, 0.625),
        )
        torch.testing.assert_close(target.model.fusion.query.weight, fusion_before)

    def test_transfer_initialization_supports_parameter_interpolation(self):
        source = self._trainer("prototype_distill")
        source.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        with torch.no_grad():
            source.model.classifier[0].weight.fill_(1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            source.save_checkpoint(str(path))
            target = self._trainer("prototype_distill")
            before = target.model.classifier[0].weight.detach().clone()
            target.initialize_transfer_from_checkpoint(
                str(path), prefixes=("classifier.",), strength=0.5
            )

        torch.testing.assert_close(
            target.model.classifier[0].weight,
            before * 0.5 + torch.full_like(before, 0.5),
        )

    def test_temperature_grid_reduces_validation_nll(self):
        trainer = self._trainer(
            "prototype_distill",
            temperature_scaling=True,
            temperature_min=0.5,
            temperature_max=10.0,
            temperature_steps=41,
        )
        logits = torch.tensor([-6.0, -4.0, 6.0, 6.0])
        target = torch.tensor([0, 1, 1, 0], dtype=torch.long)
        temperature, bias = trainer._fit_validation_temperature(logits, target)
        baseline = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target.to(dtype=logits.dtype)
        )
        calibrated = torch.nn.functional.binary_cross_entropy_with_logits(
            logits / temperature + bias, target.to(dtype=logits.dtype)
        )

        self.assertGreater(temperature, 1.0)
        self.assertLess(float(calibrated), float(baseline))

    def test_platt_bias_matches_validation_prevalence(self):
        trainer = self._trainer(
            "prototype_distill",
            temperature_scaling=True,
            temperature_fit_bias=True,
            temperature_min=1.0,
            temperature_max=2.0,
            temperature_steps=3,
        )
        logits = torch.tensor([4.0, 3.0, 2.0, 1.0, -1.0])
        target = torch.tensor([1, 0, 0, 0, 0], dtype=torch.long)
        temperature, bias = trainer._fit_validation_temperature(logits, target)
        predicted_rate = torch.sigmoid(logits / temperature + bias).mean()

        self.assertAlmostEqual(float(predicted_rate), 0.2, places=6)

    def test_guard_probability_inverts_reporting_calibration(self):
        trainer = self._trainer("prototype_distill")
        trainer.model.eval()
        with torch.no_grad():
            raw = trainer.model(self.phases[0])
        trainer.temperature = 2.5
        trainer.calibration_bias = -3.0
        calibrated = trainer._apply_temperature(raw)

        torch.testing.assert_close(
            trainer._raw_probability(calibrated),
            torch.sigmoid(raw.logits),
        )

    def test_signed_prototype_adapter_grid_is_valid(self):
        trainer = self._trainer(
            "prototype_distill",
            prototype_adapter_enabled=True,
            prototype_adapter_viewwise=True,
            prototype_adapter_weight_grid=(-1.0, 0.0, 1.0),
        )
        self.assertEqual(
            trainer.config.prototype_adapter_weight_grid,
            (-1.0, 0.0, 1.0),
        )

    def test_legacy_checkpoint_without_recalibration_fields_loads(self):
        trainer = self._trainer("prototype_distill")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            trainer.save_checkpoint(str(path))
            payload = torch.load(str(path), map_location="cpu")
            payload.pop("initial_threshold")
            for key in (
                "phase0_threshold_margin_mode",
                "recalibrate_threshold_on_adaptation",
                "threshold_ema",
                "threshold_min_positives",
            ):
                payload["trainer_config"].pop(key)
            torch.save(payload, str(path))

            restored = self._trainer("prototype_distill")
            restored.load_checkpoint(str(path), self.phases[2])

        self.assertEqual(restored.threshold, trainer.threshold)
        self.assertEqual(restored.initial_threshold, trainer.threshold)

    def test_replay_buffer_is_restored_from_checkpoint(self):
        torch.manual_seed(202)
        trainer = self._trainer("experience_replay")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        trainer.run_continual_phase(self.phases[3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.pt"
            trainer.save_checkpoint(str(path))
            restored = self._trainer("experience_replay")
            restored.load_checkpoint(str(path), self.phases[2])

        self.assertEqual(
            restored.replay_buffer.num_events, trainer.replay_buffer.num_events
        )
        expected = trainer.replay_buffer.sample(torch.device("cpu"))
        actual = restored.replay_buffer.sample(torch.device("cpu"))
        torch.testing.assert_close(expected.timestamp, actual.timestamp)
        torch.testing.assert_close(expected.global_node_ids, actual.global_node_ids)

    def test_checkpoint_rejects_different_input_context(self):
        trainer = self._trainer("prototype_distill")
        trainer.fit_phase0(self.phases[0], self.phases[1], self.phases[2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            trainer.save_checkpoint(
                str(path), context={"input_fingerprint": {"sha256": "a"}}
            )
            restored = self._trainer("prototype_distill")
            with self.assertRaisesRegex(ValueError, "context"):
                restored.load_checkpoint(
                    str(path),
                    self.phases[2],
                    expected_context={"input_fingerprint": {"sha256": "b"}},
                )


if __name__ == "__main__":
    unittest.main()
