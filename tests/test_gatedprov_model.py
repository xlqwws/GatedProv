import unittest

import torch
import torch.nn.functional as functional

from data import (
    AttributeTokenizer,
    AuditEventParser,
    TemporalSplitConfig,
    build_phases,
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
    inverse_sqrt_class_weights,
    sample_mask_positions,
)


class GatedProvModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        records = [
            {
                "src": "process-a",
                "dst": "file-a",
                "src_type": "process",
                "dst_type": "file",
                "event_type": "write",
                "timestamp": 1.0,
                "src_attribute": {"command": "bash write normal"},
                "dst_attribute": {"path": "/tmp/a"},
                "event_label": 0,
            },
            {
                "src": "process-b",
                "dst": "process-a",
                "src_type": "process",
                "dst_type": "process",
                "event_type": "fork",
                "timestamp": 2.0,
                "src_attribute": {"command": "python worker"},
                "dst_attribute": {"command": "bash write normal"},
                "event_label": 0,
            },
            {
                "src": "process-a",
                "dst": "socket-a",
                "src_type": "process",
                "dst_type": "socket",
                "event_type": "connect",
                "timestamp": 3.0,
                "src_attribute": {"command": "bash connect remote"},
                "dst_attribute": {"address": "10.0.0.8"},
                "event_label": 1,
            },
            {
                "src": "process-b",
                "dst": "file-b",
                "src_type": "process",
                "dst_type": "file",
                "event_type": "read",
                "timestamp": 4.0,
                "src_attribute": {"command": "python read secret"},
                "dst_attribute": {"path": "/etc/secret"},
                "event_label": 1,
            },
        ]
        self.parser = AuditEventParser(
            tokenizer=AttributeTokenizer(max_length=8, min_frequency=1)
        )
        events = self.parser.parse_records(records)
        self.parser.fit_feature_vocabulary(events)
        batch = self.parser.collate_events(events)
        self.phase = build_phases(
            batch,
            TemporalSplitConfig(
                mode="fixed_event_count",
                events_per_phase=20,
                adaptation_label_ratio=0.5,
            ),
        )[0]

    def _config(self, **overrides):
        dimension = 12
        values = {
            "attribute": AttributeEncoderConfig(
                num_node_types=len(self.parser.node_types),
                attribute_vocab_size=len(self.parser.tokenizer),
                max_length=8,
                type_embedding_dim=4,
                token_embedding_dim=8,
                output_dim=dimension,
                transformer_layers=1,
                transformer_heads=2,
                dropout=0.0,
            ),
            "structural": StructuralEncoderConfig(
                num_node_types=len(self.parser.node_types),
                num_event_types=len(self.parser.event_types),
                node_type_embedding_dim=8,
                edge_type_embedding_dim=8,
                hidden_dim=12,
                output_dim=dimension,
                heads=3,
                dropout=0.0,
            ),
            "causal": CausalTGNConfig(
                num_node_types=len(self.parser.node_types),
                num_event_types=len(self.parser.event_types),
                memory_dim=12,
                message_dim=10,
                time_dim=6,
                event_type_embedding_dim=7,
                output_dim=dimension,
                dropout=0.0,
            ),
            "fusion": GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=3,
                dropout=0.0,
                fusion_type="gatedprov",
                gate_hidden_dim=7,
            ),
            "classifier_hidden_dim": 8,
            "classifier_dropout": 0.0,
        }
        values.update(overrides)
        return GatedProvConfig(**values)

    def _masks(self):
        endpoint_valid = torch.stack(
            (self.phase.src_attr_mask, self.phase.dst_attr_mask), dim=1
        ).reshape(-1, self.phase.src_attr_mask.shape[1])
        generator = torch.Generator().manual_seed(41)
        attribute_mask = sample_mask_positions(
            endpoint_valid, ratio=0.25, generator=generator
        )
        node_mask = torch.zeros(self.phase.num_nodes, dtype=torch.bool)
        node_mask[0] = True
        return attribute_mask, node_mask

    def test_end_to_end_outputs_and_temporal_state(self):
        model = GatedProv(self._config()).eval()
        attribute_mask, node_mask = self._masks()
        output = model(
            self.phase,
            masked_node_mask=node_mask,
            masked_attribute_positions=attribute_mask,
        )

        node_count = self.phase.num_nodes
        self.assertEqual(tuple(output.logits.shape), (node_count,))
        self.assertEqual(tuple(output.probability.shape), (node_count,))
        self.assertEqual(tuple(output.fused.shape), (node_count, 12))
        self.assertEqual(tuple(output.view_embeddings.shape), (node_count, 3, 12))
        self.assertEqual(tuple(output.attention.shape), (node_count, 3, 3, 3))
        self.assertEqual(tuple(output.input_gate.shape), (node_count, 3, 3, 3))
        self.assertEqual(output.temporal_state.capacity, len(self.parser.node_ids))
        self.assertTrue(torch.all((output.probability >= 0) & (output.probability <= 1)).item())

    def test_unified_multitask_loss_backpropagates_to_all_components(self):
        model = GatedProv(
            self._config(
                view_auxiliary_heads=True,
                event_auxiliary_head=True,
                event_type_embedding_dim=5,
            )
        ).train()
        attribute_mask, node_mask = self._masks()
        output = model(
            self.phase,
            masked_node_mask=node_mask,
            masked_attribute_positions=attribute_mask,
        )
        edge_weights = inverse_sqrt_class_weights(
            self.phase.edge_type,
            num_event_types=len(self.parser.event_types),
        )
        distillation = output.fused.square().mean()
        criterion = GatedProvLoss(
            GatedProvLossConfig(
                lambda_struct=0.2,
                lambda_causal=0.3,
                lambda_attr=0.4,
                lambda_kd=0.5,
                lambda_view_detection=0.6,
                lambda_event_detection=0.9,
                lambda_attention_balance=0.7,
                lambda_prototype_rehearsal=0.8,
            )
        )
        losses = criterion(
            output,
            node_target=self.phase.node_label,
            node_label_mask=self.phase.label_mask,
            edge_class_weights=edge_weights,
            distillation_loss=distillation,
            prototype_rehearsal_loss=distillation * 0.5,
            event_target=self.phase.event_label,
            event_label_mask=self.phase.event_label >= 0,
        )
        expected = losses.detection
        expected = expected + 0.2 * losses.structure
        expected = expected + 0.3 * losses.causal
        expected = expected + 0.4 * losses.attribute
        expected = expected + 0.5 * losses.distillation
        expected = expected + 0.6 * losses.view_detection
        expected = expected + 0.9 * losses.event_detection
        expected = expected + 0.7 * losses.attention_balance
        expected = expected + 0.8 * losses.prototype_rehearsal
        torch.testing.assert_close(losses.total, expected)
        self.assertTrue(torch.isfinite(losses.total).item())
        losses.total.backward()

        self.assertIsNotNone(model.classifier[-1].weight.grad)
        self.assertIsNotNone(model.attribute_encoder.attribute_decoder.weight.grad)
        self.assertIsNotNone(model.structural_encoder.node_type_decoder.weight.grad)
        self.assertIsNotNone(model.causal_encoder.edge_type_predictor[-1].weight.grad)
        self.assertIsNotNone(model.fusion.score_gate.alpha_beta_logits.grad)
        self.assertIsNotNone(model.view_classifiers[0].weight.grad)
        self.assertIsNotNone(model.event_classifier[-1].weight.grad)
        self.assertIsNotNone(model.event_type_embedding.weight.grad)

    def test_event_auxiliary_logits_can_be_skipped_during_inference(self):
        model = GatedProv(
            self._config(
                event_auxiliary_head=True,
                event_type_embedding_dim=5,
            )
        ).eval()

        output = model(self.phase, compute_event_logits=False)

        self.assertIsNone(output.event_logits)
        self.assertEqual(tuple(output.logits.shape), (self.phase.num_nodes,))

    def test_disabled_views_are_not_instantiated_or_attended(self):
        model = GatedProv(
            self._config(
                use_attribute=False,
                use_structure=True,
                use_causal=False,
            )
        ).eval()
        output = model(self.phase)

        self.assertIsNone(model.attribute_encoder)
        self.assertIsNone(model.causal_encoder)
        self.assertIsNone(output.attribute)
        self.assertIsNone(output.causal)
        self.assertIsNone(output.temporal_state)
        self.assertTrue(torch.all(output.view_embeddings[:, 0] == 0).item())
        self.assertTrue(torch.all(output.view_embeddings[:, 2] == 0).item())
        self.assertTrue(torch.all(output.attention[:, :, :, 0] == 0).item())
        self.assertTrue(torch.all(output.attention[:, :, :, 2] == 0).item())
        parameter_names = [name for name, _ in model.named_parameters()]
        self.assertFalse(any(name.startswith("attribute_encoder") for name in parameter_names))
        self.assertFalse(any(name.startswith("causal_encoder") for name in parameter_names))

    def test_temporal_snapshot_replay_is_deterministic(self):
        model = GatedProv(self._config()).eval()
        state = model.causal_encoder.initial_state(len(self.parser.node_ids))
        snapshot = state.clone(detach=True)
        first = model(self.phase, temporal_state=snapshot.clone(detach=True))
        second = model(self.phase, temporal_state=snapshot.clone(detach=True))

        torch.testing.assert_close(first.logits, second.logits)
        torch.testing.assert_close(
            first.temporal_state.memory, second.temporal_state.memory
        )
        torch.testing.assert_close(state.memory, snapshot.memory)

    def test_detection_loss_ignores_unlabelled_nodes(self):
        model = GatedProv(self._config()).eval()
        output = model(self.phase)
        criterion = GatedProvLoss(
            GatedProvLossConfig(
                lambda_struct=0.0,
                lambda_causal=0.0,
                lambda_attr=0.0,
                lambda_kd=0.0,
            )
        )
        label_mask = torch.zeros_like(self.phase.label_mask)
        label_mask[0] = True
        first = criterion(output, self.phase.node_label, label_mask)
        changed = self.phase.node_label.clone()
        changed[~label_mask] = 1 - changed[~label_mask]
        second = criterion(output, changed, label_mask)

        torch.testing.assert_close(first.detection, second.detection)

    def test_detection_loss_uses_only_visible_labels_for_auto_weight(self):
        model = GatedProv(self._config()).eval()
        output = model(self.phase)
        mask = self.phase.label_mask.clone()
        criterion = GatedProvLoss(
            GatedProvLossConfig(
                lambda_struct=0.0,
                lambda_causal=0.0,
                lambda_attr=0.0,
                lambda_kd=0.0,
                auto_positive_weight=True,
                positive_weight_cap=10.0,
            )
        )
        result = criterion(output, self.phase.node_label, mask)
        target = self.phase.node_label[mask]
        positives = int((target == 1).sum().item())
        negatives = int((target == 0).sum().item())
        expected_weight = min(negatives / positives, 10.0)
        expected = functional.binary_cross_entropy_with_logits(
            output.logits[mask],
            target.to(dtype=output.logits.dtype),
            pos_weight=output.logits.new_tensor(expected_weight),
        )
        torch.testing.assert_close(result.detection, expected)

    def test_focal_detection_loss_downweights_easy_examples(self):
        model = GatedProv(self._config()).eval()
        output = model(self.phase)
        mask = self.phase.label_mask.clone()
        config = GatedProvLossConfig(
            lambda_struct=0.0,
            lambda_causal=0.0,
            lambda_attr=0.0,
            lambda_kd=0.0,
            auto_positive_weight=False,
            focal_gamma=2.0,
        )
        result = GatedProvLoss(config)(output, self.phase.node_label, mask)
        logits = output.logits[mask]
        target = self.phase.node_label[mask].to(dtype=logits.dtype)
        bce = functional.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        probability = torch.sigmoid(logits)
        probability_target = (
            probability * target + (1.0 - probability) * (1.0 - target)
        )
        expected = (((1.0 - probability_target) ** 2.0) * bce).mean()

        torch.testing.assert_close(result.detection, expected)

    def test_pairwise_ranking_prefers_separated_attack_logits(self):
        criterion = GatedProvLoss(
            GatedProvLossConfig(
                lambda_pairwise_ranking=1.0,
                pairwise_ranking_margin=0.2,
                pairwise_ranking_negative_samples=2,
            )
        )
        target = torch.tensor([1, 1, 0, 0], dtype=torch.long)
        separated = criterion._pairwise_ranking_loss(
            torch.tensor([2.0, 1.5, -1.0, -2.0]), target
        )
        inverted = criterion._pairwise_ranking_loss(
            torch.tensor([-1.0, -2.0, 2.0, 1.5]), target
        )

        self.assertLess(float(separated), float(inverted))


if __name__ == "__main__":
    unittest.main()
