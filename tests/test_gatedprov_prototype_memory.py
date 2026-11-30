import inspect
import unittest

import torch

from continual import PrototypeMemory, PrototypeMemoryConfig


class PrototypeMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    @staticmethod
    def _three_view(base):
        return torch.stack((base, base, base), dim=1)

    def test_class_balanced_capacity_is_enforced_per_view(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=4,
                capacity_per_view=4,
                num_classes=2,
            )
        )
        base = torch.randn(12, 4)
        labels = torch.tensor([0] * 6 + [1] * 6, dtype=torch.long)
        stats = memory.update(
            self._three_view(base),
            labels,
            torch.ones(12, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )

        self.assertEqual(stats.accepted_samples, 12)
        self.assertEqual(stats.prototypes_per_view, {
            "attribute": 4,
            "structure": 4,
            "causal": 4,
        })
        for bank in memory.banks.values():
            self.assertEqual(int((bank.labels == 0).sum().item()), 2)
            self.assertEqual(int((bank.labels == 1).sum().item()), 2)
            torch.testing.assert_close(
                bank.embeddings[bank.valid].norm(dim=-1),
                torch.ones(4),
            )

    def test_distillation_is_class_aware(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=2,
                num_classes=2,
            )
        )
        base = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        labels = torch.tensor([0, 1], dtype=torch.long)
        memory.update(
            self._three_view(base),
            labels,
            torch.ones(2, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )
        # This is identical to the class-1 prototype, but is labelled class 0.
        current = self._three_view(torch.tensor([[-1.0, 0.0]]))
        output = memory.distillation_loss(
            current,
            torch.tensor([0]),
            torch.tensor([True]),
        )

        torch.testing.assert_close(output.total, torch.tensor(2.0))
        self.assertEqual(output.matched_per_view["attribute"], 1)

    def test_class_margin_is_positive_for_malicious_prototype(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=2,
                num_classes=2,
            )
        )
        base = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        memory.update(
            self._three_view(base),
            torch.tensor([0, 1]),
            torch.ones(2, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )
        query = self._three_view(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))
        margin = memory.class_margin(query)
        margin_by_view = memory.class_margin_by_view(query)

        torch.testing.assert_close(margin, torch.tensor([2.0, -2.0]))
        torch.testing.assert_close(
            margin_by_view,
            torch.tensor([[2.0, 2.0, 2.0], [-2.0, -2.0, -2.0]]),
        )

    def test_centroid_margin_is_independent_of_nearest_support(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=4,
                num_classes=2,
                similarity_aggregation="centroid",
            )
        )
        base = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        )
        memory.update(
            self._three_view(base),
            torch.tensor([0, 0, 1, 1]),
            torch.ones(4, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )
        query = self._three_view(torch.tensor([[1.0, 0.0]]))
        margin = memory.class_margin(query)

        torch.testing.assert_close(
            margin, torch.tensor([-2.0 ** 0.5]), rtol=1.0e-5, atol=1.0e-5
        )

    def test_topk_mean_margin_uses_local_multimodal_support(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=4,
                num_classes=2,
                similarity_aggregation="topk_mean",
                similarity_topk=2,
            )
        )
        base = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.6, 0.8]]
        )
        memory.update(
            self._three_view(base),
            torch.tensor([0, 0, 1, 1]),
            torch.ones(4, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )
        query = self._three_view(torch.tensor([[1.0, 0.0]]))

        torch.testing.assert_close(
            memory.class_margin(query), torch.tensor([0.2]), atol=1.0e-6,
            rtol=1.0e-6,
        )

    def test_similarity_topk_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "similarity_topk"):
            PrototypeMemoryConfig(
                embedding_dim=2,
                similarity_aggregation="topk_mean",
                similarity_topk=0,
            )

    def test_contrastive_margin_repels_opposite_class_prototypes(self):
        base_config = PrototypeMemoryConfig(
            embedding_dim=2,
            capacity_per_view=2,
            num_classes=2,
        )
        margin_config = PrototypeMemoryConfig(
            embedding_dim=2,
            capacity_per_view=2,
            num_classes=2,
            contrastive_margin=0.2,
        )
        base_memory = PrototypeMemory(base_config)
        margin_memory = PrototypeMemory(margin_config)
        stored = self._three_view(
            torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        )
        labels = torch.tensor([0, 1], dtype=torch.long)
        mask = torch.ones(2, dtype=torch.bool)
        for memory in (base_memory, margin_memory):
            memory.update(stored, labels, mask, 0, "phase0_train")
        current = self._three_view(torch.tensor([[-1.0, 0.0]]))
        base_loss = base_memory.distillation_loss(
            current, torch.tensor([0]), torch.tensor([True])
        ).total
        margin_loss = margin_memory.distillation_loss(
            current, torch.tensor([0]), torch.tensor([True])
        ).total

        torch.testing.assert_close(base_loss, torch.tensor(2.0))
        torch.testing.assert_close(margin_loss, torch.tensor(4.2))

    def test_distillation_has_gradient_only_through_current_embedding(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=2,
                num_classes=2,
            )
        )
        stored = self._three_view(
            torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        )
        labels = torch.tensor([0, 1], dtype=torch.long)
        mask = torch.ones(2, dtype=torch.bool)
        memory.update(stored, labels, mask, phase_id=0, source="phase0_train")
        current = self._three_view(torch.tensor([[0.0, 1.0]])).requires_grad_()
        loss = memory.distillation_loss(
            current, torch.tensor([0]), torch.tensor([True])
        ).total
        loss.backward()

        self.assertIsNotNone(current.grad)
        self.assertGreater(float(current.grad.abs().sum().item()), 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in memory.parameters()))

    def test_online_update_increases_support_without_growing_capacity(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2,
                capacity_per_view=2,
                num_classes=2,
            )
        )
        base = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        labels = torch.tensor([0, 1], dtype=torch.long)
        mask = torch.ones(2, dtype=torch.bool)
        memory.update(
            self._three_view(base), labels, mask, 0, "phase0_train"
        )
        before_bytes = memory.tensor_bytes()
        memory.update(
            self._three_view(base), labels, mask, 1, "adaptation"
        )

        self.assertEqual(memory.tensor_bytes(), before_bytes)
        for bank in memory.banks.values():
            self.assertEqual(bank.size, 2)
            self.assertEqual(sorted(bank.counts[bank.valid].tolist()), [2, 2])

    def test_rehearsal_batch_contains_no_raw_events_and_one_view_per_row(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(
                embedding_dim=2, capacity_per_view=2, num_classes=2
            )
        )
        base = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        labels = torch.tensor([0, 1])
        memory.update(
            self._three_view(base),
            labels,
            torch.ones(2, dtype=torch.bool),
            0,
            "phase0_train",
        )
        batch = memory.rehearsal_batch(torch.device("cpu"), torch.float32)

        self.assertIsNotNone(batch)
        self.assertEqual(tuple(batch.view_embeddings.shape), (6, 3, 2))
        self.assertTrue(torch.all(batch.view_mask.sum(dim=1) == 1).item())
        self.assertEqual(sorted(batch.labels.tolist()), [0, 0, 0, 1, 1, 1])

    def test_view_mask_prevents_disabled_view_update(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(embedding_dim=3, capacity_per_view=4)
        )
        base = torch.randn(4, 3)
        labels = torch.tensor([0, 0, 1, 1])
        view_mask = torch.tensor([[True, True, False]] * 4)
        memory.update(
            self._three_view(base),
            labels,
            torch.ones(4, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
            view_mask=view_mask,
        )

        self.assertGreater(memory.banks["attribute"].size, 0)
        self.assertGreater(memory.banks["structure"].size, 0)
        self.assertEqual(memory.banks["causal"].size, 0)

    def test_evaluation_source_is_rejected_without_mutation(self):
        memory = PrototypeMemory(
            PrototypeMemoryConfig(embedding_dim=2, capacity_per_view=2)
        )
        before = {
            key: value.clone() for key, value in memory.state_dict().items()
        }
        with self.assertRaisesRegex(ValueError, "phase0_train or adaptation"):
            memory.update(
                torch.randn(2, 3, 2),
                torch.tensor([0, 1]),
                torch.ones(2, dtype=torch.bool),
                phase_id=1,
                source="evaluation",
            )

        for key, value in memory.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_state_dict_roundtrip_and_no_raw_event_interface(self):
        config = PrototypeMemoryConfig(
            embedding_dim=2, capacity_per_view=2
        )
        memory = PrototypeMemory(config)
        base = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        labels = torch.tensor([0, 1])
        memory.update(
            self._three_view(base),
            labels,
            torch.ones(2, dtype=torch.bool),
            phase_id=0,
            source="phase0_train",
        )
        restored = PrototypeMemory(config)
        restored.load_state_dict(memory.state_dict())

        for key, value in memory.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key])
            self.assertNotIn("event", key)
            self.assertNotIn("attribute_token", key)
            self.assertNotIn("edge_index", key)
        update_parameters = inspect.signature(memory.update).parameters
        self.assertNotIn("raw_events", update_parameters)


if __name__ == "__main__":
    unittest.main()
