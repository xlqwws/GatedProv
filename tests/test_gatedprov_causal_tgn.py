import unittest

import torch

from models import (
    CausalTGN,
    CausalTGNConfig,
    inverse_sqrt_class_weights,
    weighted_edge_type_loss,
)


class CausalTGNTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = CausalTGN(
            CausalTGNConfig(
                num_node_types=5,
                num_event_types=4,
                memory_dim=12,
                message_dim=10,
                time_dim=6,
                event_type_embedding_dim=7,
                output_dim=8,
                dropout=0.0,
            )
        ).eval()

    @staticmethod
    def _stream(edge_type=None):
        return {
            "src": torch.tensor([0, 1, 0], dtype=torch.long),
            "dst": torch.tensor([1, 2, 2], dtype=torch.long),
            "src_type": torch.tensor([1, 2, 1], dtype=torch.long),
            "dst_type": torch.tensor([2, 3, 3], dtype=torch.long),
            "edge_type": torch.tensor(
                [1, 2, 3] if edge_type is None else edge_type,
                dtype=torch.long,
            ),
            "timestamp": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            "output_node_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        }

    def test_shapes_memory_growth_and_last_update(self):
        inputs = self._stream()
        inputs["src"] = torch.tensor([2, 5, 2], dtype=torch.long)
        inputs["dst"] = torch.tensor([5, 7, 7], dtype=torch.long)
        inputs["output_node_ids"] = torch.tensor([2, 5, 7], dtype=torch.long)
        output = self.model(**inputs)

        self.assertEqual(tuple(output.embedding.shape), (3, 8))
        self.assertEqual(tuple(output.edge_type_logits.shape), (3, 4))
        self.assertEqual(output.state.capacity, 8)
        self.assertEqual(output.state.memory_dim, 12)
        self.assertEqual(float(output.state.last_update[2].item()), 3.0)
        self.assertEqual(float(output.state.last_update[5].item()), 2.0)
        self.assertEqual(float(output.state.last_update[7].item()), 3.0)

    def test_current_edge_type_is_not_visible_to_its_prediction(self):
        base = {
            "src": torch.tensor([0], dtype=torch.long),
            "dst": torch.tensor([1], dtype=torch.long),
            "src_type": torch.tensor([1], dtype=torch.long),
            "dst_type": torch.tensor([2], dtype=torch.long),
            "timestamp": torch.tensor([4.0], dtype=torch.float64),
            "output_node_ids": torch.tensor([0, 1], dtype=torch.long),
        }
        state = self.model.initial_state(2)
        first = self.model(
            edge_type=torch.tensor([1]), state=state.clone(), **base
        )
        second = self.model(
            edge_type=torch.tensor([3]), state=state.clone(), **base
        )

        torch.testing.assert_close(first.edge_type_logits, second.edge_type_logits)
        self.assertFalse(torch.allclose(first.state.memory, second.state.memory))

    def test_forward_does_not_mutate_input_state(self):
        state = self.model.initial_state(3)
        state.memory[0, 0] = 2.0
        snapshot = state.clone()
        output = self.model(state=state, **self._stream())

        torch.testing.assert_close(state.memory, snapshot.memory)
        torch.testing.assert_close(state.last_update, snapshot.last_update, equal_nan=True)
        self.assertNotEqual(output.state.memory.data_ptr(), state.memory.data_ptr())

    def test_equal_timestamp_group_is_permutation_invariant(self):
        common = {
            "src": torch.tensor([0, 1], dtype=torch.long),
            "dst": torch.tensor([2, 2], dtype=torch.long),
            "src_type": torch.tensor([1, 2], dtype=torch.long),
            "dst_type": torch.tensor([3, 3], dtype=torch.long),
            "edge_type": torch.tensor([1, 2], dtype=torch.long),
            "timestamp": torch.tensor([5.0, 5.0], dtype=torch.float64),
            "output_node_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        }
        first = self.model(**common)
        permutation = torch.tensor([1, 0], dtype=torch.long)
        permuted = {
            key: value.index_select(0, permutation)
            if key != "output_node_ids"
            else value
            for key, value in common.items()
        }
        second = self.model(**permuted)

        torch.testing.assert_close(first.state.memory, second.state.memory)
        torch.testing.assert_close(first.embedding, second.embedding)
        torch.testing.assert_close(
            first.edge_type_logits,
            second.edge_type_logits.index_select(0, permutation),
        )

    def test_rejects_nonchronological_events(self):
        inputs = self._stream()
        inputs["timestamp"] = torch.tensor([1.0, 3.0, 2.0])
        with self.assertRaisesRegex(ValueError, "chronologically"):
            self.model(**inputs)

    def test_rejects_event_older_than_persistent_memory(self):
        state = self.model.initial_state(3)
        state.last_update[0] = 10.0
        inputs = self._stream()
        with self.assertRaisesRegex(ValueError, "precedes stored"):
            self.model(state=state, **inputs)

    def test_empty_stream_can_expand_state_for_output_nodes(self):
        empty = torch.empty((0,), dtype=torch.long)
        output = self.model(
            src=empty,
            dst=empty,
            src_type=empty,
            dst_type=empty,
            edge_type=empty,
            timestamp=torch.empty((0,), dtype=torch.float64),
            output_node_ids=torch.tensor([3], dtype=torch.long),
        )

        self.assertEqual(output.state.capacity, 4)
        self.assertEqual(tuple(output.embedding.shape), (1, 8))
        self.assertEqual(tuple(output.edge_type_logits.shape), (0, 4))

    def test_weighted_edge_loss_and_class_weights(self):
        output = self.model(**self._stream())
        target = torch.tensor([0, 0, 1], dtype=torch.long)
        weights = inverse_sqrt_class_weights(target, num_event_types=4)
        loss = weighted_edge_type_loss(output, target, weights)

        self.assertGreater(float(weights[1].item()), float(weights[0].item()))
        self.assertEqual(float(weights[2].item()), 0.0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        predictor = self.model.edge_type_predictor[-1]
        self.assertIsNotNone(predictor.weight.grad)

    def test_detection_embedding_backpropagates_through_memory_updates(self):
        output = self.model(**self._stream())
        loss = output.embedding.square().mean()
        loss.backward()

        self.assertIsNotNone(self.model.event_type_embedding.weight.grad)
        self.assertIsNotNone(self.model.memory_updater.weight_ih.grad)
        self.assertGreater(
            float(self.model.event_type_embedding.weight.grad.abs().sum().item()),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
