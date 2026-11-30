import inspect
import unittest

import torch

from models import (
    AttributeEncoder,
    AttributeEncoderConfig,
    StructuralEncoder,
    StructuralEncoderConfig,
    masked_attribute_loss,
    masked_node_type_loss,
)


class AttributeEncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = AttributeEncoder(
            AttributeEncoderConfig(
                num_node_types=5,
                attribute_vocab_size=20,
                max_length=6,
                type_embedding_dim=4,
                token_embedding_dim=8,
                output_dim=12,
                transformer_layers=1,
                transformer_heads=2,
                dropout=0.0,
            )
        ).eval()

    def test_shapes_and_attribute_reconstruction(self):
        node_type = torch.tensor([1, 2, 3], dtype=torch.long)
        tokens = torch.tensor(
            [[4, 5, 0, 0], [6, 7, 8, 0], [9, 0, 0, 0]], dtype=torch.long
        )
        mask = tokens.ne(0)
        output = self.model(node_type, tokens, mask)

        self.assertEqual(tuple(output.embedding.shape), (3, 12))
        self.assertEqual(tuple(output.attr_logits.shape), (3, 4, 20))
        self.assertEqual(tuple(output.token_hidden.shape), (3, 4, 8))

    def test_padding_tokens_do_not_change_embedding(self):
        node_type = torch.tensor([1], dtype=torch.long)
        mask = torch.tensor([[True, True, False, False]])
        first = torch.tensor([[4, 5, 0, 0]], dtype=torch.long)
        second = torch.tensor([[4, 5, 17, 18]], dtype=torch.long)

        first_output = self.model(node_type, first, mask).embedding
        second_output = self.model(node_type, second, mask).embedding

        torch.testing.assert_close(first_output, second_output)

    def test_forward_interface_has_no_graph_input(self):
        parameters = inspect.signature(self.model.forward).parameters
        self.assertEqual(
            list(parameters),
            ["node_type", "attribute_token_ids", "attribute_mask"],
        )

    def test_masked_attribute_loss_ignores_unselected_tokens(self):
        node_type = torch.tensor([1], dtype=torch.long)
        tokens = torch.tensor([[4, 5, 6, 0]], dtype=torch.long)
        valid_mask = tokens.ne(0)
        masked_positions = torch.tensor([[False, True, False, False]])
        output = self.model(node_type, tokens, valid_mask)
        first_loss = masked_attribute_loss(output, tokens, masked_positions)
        changed_targets = tokens.clone()
        changed_targets[0, 0] = 12
        changed_targets[0, 2] = 13
        second_loss = masked_attribute_loss(
            output, changed_targets, masked_positions
        )

        torch.testing.assert_close(first_loss, second_loss)
        first_loss.backward()
        self.assertIsNotNone(self.model.attribute_decoder.weight.grad)

    def test_sparse_reconstruction_matches_dense_loss(self):
        node_type = torch.tensor([1, 2], dtype=torch.long)
        tokens = torch.tensor([[4, 5, 6, 0], [7, 8, 0, 0]], dtype=torch.long)
        valid_mask = tokens.ne(0)
        masked_positions = torch.tensor(
            [[False, True, False, False], [True, False, False, False]]
        )
        corrupted = tokens.masked_fill(masked_positions, 3)
        dense = self.model(node_type, corrupted, valid_mask)
        sparse = self.model.forward_sparse(
            node_type, corrupted, valid_mask, masked_positions
        )
        dense_loss = masked_attribute_loss(dense, tokens, masked_positions)
        sparse_loss = masked_attribute_loss(
            sparse,
            tokens,
            masked_positions,
            decoder=self.model.attribute_decoder,
            decoder_batch_size=1,
        )

        self.assertEqual(tuple(sparse.attr_logits.shape), (0, 20))
        self.assertEqual(tuple(sparse.token_hidden.shape), (2, 8))
        torch.testing.assert_close(dense.embedding, sparse.embedding)
        torch.testing.assert_close(dense_loss, sparse_loss)


class StructuralEncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = StructuralEncoder(
            StructuralEncoderConfig(
                num_node_types=6,
                num_event_types=5,
                node_type_embedding_dim=8,
                edge_type_embedding_dim=8,
                hidden_dim=12,
                output_dim=12,
                heads=3,
                dropout=0.0,
                add_self_loops=True,
            )
        ).eval()
        self.node_type = torch.tensor([1, 2, 3, 2], dtype=torch.long)
        self.edge_index = torch.tensor(
            [[0, 1, 2, 0], [1, 2, 3, 3]], dtype=torch.long
        )
        self.edge_type = torch.tensor([1, 2, 3, 1], dtype=torch.long)

    def test_two_layer_edge_aware_shapes(self):
        masked = torch.tensor([False, True, False, False])
        output = self.model(
            self.node_type, self.edge_index, self.edge_type, masked
        )

        self.assertEqual(tuple(output.embedding.shape), (4, 12))
        self.assertEqual(tuple(output.node_type_logits.shape), (4, 6))
        # Four observed edges plus one self-loop per node.
        self.assertEqual(tuple(output.attention[0].shape), (8, 3))
        self.assertEqual(tuple(output.attention[1].shape), (8, 3))

    def test_event_type_changes_structural_representation(self):
        first = self.model(
            self.node_type, self.edge_index, self.edge_type
        ).embedding
        changed_edge_type = self.edge_type.clone()
        changed_edge_type[0] = 4
        second = self.model(
            self.node_type, self.edge_index, changed_edge_type
        ).embedding

        self.assertFalse(torch.allclose(first, second))

    def test_masked_loss_ignores_unmasked_targets(self):
        masked = torch.tensor([False, True, False, True])
        output = self.model(
            self.node_type, self.edge_index, self.edge_type, masked
        )
        first_loss = masked_node_type_loss(output, self.node_type, masked)
        changed_target = self.node_type.clone()
        changed_target[~masked] = 5
        second_loss = masked_node_type_loss(output, changed_target, masked)

        torch.testing.assert_close(first_loss, second_loss)
        first_loss.backward()
        self.assertIsNotNone(self.model.masked_node_embedding.grad)

    def test_empty_edge_graph_uses_residual_and_self_loops(self):
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.empty((0,), dtype=torch.long)
        output = self.model(self.node_type, edge_index, edge_type)

        self.assertEqual(tuple(output.embedding.shape), (4, 12))
        self.assertTrue(torch.isfinite(output.embedding).all().item())
        self.assertEqual(tuple(output.attention[0].shape), (4, 3))

    def test_forward_accepts_only_type_graph_inputs(self):
        parameters = inspect.signature(self.model.forward).parameters
        self.assertEqual(
            list(parameters),
            ["node_type", "edge_index", "edge_type", "masked_node_mask"],
        )


if __name__ == "__main__":
    unittest.main()
