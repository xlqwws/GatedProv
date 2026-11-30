import unittest

import torch

from models import (
    AdaptiveFeedForward,
    DynamicScoreGate,
    GatedFusion,
    GatedFusionConfig,
)


class DynamicScoreGateTests(unittest.TestCase):
    def test_implements_declared_pre_softmax_equation(self):
        torch.manual_seed(23)
        gate = DynamicScoreGate(num_views=3, num_heads=2, hidden_dim=5)
        scores = torch.randn(4, 2, 3, 3)
        output = gate(scores)

        update = gate.phi_update(scores)
        mixture = torch.softmax(gate.alpha_beta_logits, dim=-1)
        alpha = mixture[:, 0].view(1, 2, 1, 1)
        beta = mixture[:, 1].view(1, 2, 1, 1)
        expected_candidate = alpha * torch.nn.functional.silu(update)
        expected_candidate = expected_candidate + beta * torch.tanh(update)
        expected_scores = output.output_gate * (
            output.input_gate * expected_candidate
            + output.memory_gate * scores
        )

        torch.testing.assert_close(output.candidate_scores, expected_candidate)
        torch.testing.assert_close(output.gated_scores, expected_scores)
        torch.testing.assert_close(output.alpha + output.beta, torch.ones_like(output.alpha))

    def test_disabled_branches_remove_parameters_and_use_declared_constants(self):
        gate = DynamicScoreGate(
            num_views=3,
            num_heads=1,
            use_input_gate=False,
            use_memory_gate=False,
            use_output_gate=False,
        )
        output = gate(torch.randn(2, 1, 3, 3))

        torch.testing.assert_close(output.input_gate, torch.zeros_like(output.input_gate))
        torch.testing.assert_close(output.memory_gate, torch.zeros_like(output.memory_gate))
        torch.testing.assert_close(output.output_gate, torch.ones_like(output.output_gate))
        self.assertIsNone(gate.phi_input)
        self.assertIsNone(gate.phi_memory)
        self.assertIsNone(gate.phi_output)

    def test_adaptive_feedforward_implements_declared_equation(self):
        torch.manual_seed(27)
        module = AdaptiveFeedForward(
            dimension=6, hidden_multiplier=2, dropout=0.0, adaptive=True
        ).eval()
        tokens = torch.randn(2, 3, 6)
        output = module(tokens)
        candidate = module.feedforward(tokens)
        gates = torch.sigmoid(
            module.gate_projection(torch.cat((tokens, candidate), dim=-1))
        )
        input_gate, memory_gate, output_gate = gates.chunk(3, dim=-1)
        expected = module.normalization(
            tokens
            + output_gate * (input_gate * candidate + memory_gate * tokens)
        )

        torch.testing.assert_close(output.output, expected)
        torch.testing.assert_close(output.input_gate, input_gate)
        torch.testing.assert_close(output.memory_gate, memory_gate)
        torch.testing.assert_close(output.output_gate, output_gate)


class GatedFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.tokens = torch.randn(4, 3, 12)

    @staticmethod
    def _model(fusion_type, **overrides):
        values = {
            "dimension": 12,
            "num_views": 3,
            "num_heads": 3,
            "dropout": 0.0,
            "fusion_type": fusion_type,
            "gate_hidden_dim": 7,
        }
        values.update(overrides)
        return GatedFusion(GatedFusionConfig(**values)).eval()

    def test_gatedprov_returns_required_gates_and_attention(self):
        output = self._model("gatedprov")(self.tokens)

        self.assertEqual(tuple(output.fused.shape), (4, 12))
        self.assertEqual(tuple(output.tokens.shape), (4, 3, 12))
        self.assertEqual(tuple(output.attention.shape), (4, 3, 3, 3))
        self.assertEqual(tuple(output.input_gate.shape), (4, 3, 3, 3))
        self.assertEqual(tuple(output.ffn_input_gate.shape), (4, 3, 12))
        torch.testing.assert_close(
            output.attention.sum(dim=-1),
            torch.ones((4, 3, 3)),
        )
        for gate in (output.input_gate, output.memory_gate, output.output_gate):
            self.assertTrue(torch.all((gate >= 0.0) & (gate <= 1.0)).item())

    def test_masked_view_cannot_affect_fused_output(self):
        model = self._model("gatedprov")
        view_mask = torch.tensor(
            [[True, True, False]] * self.tokens.shape[0], dtype=torch.bool
        )
        changed = self.tokens.clone()
        changed[:, 2] = changed[:, 2] + 1000.0
        first = model(self.tokens, view_mask)
        second = model(changed, view_mask)

        torch.testing.assert_close(first.fused, second.fused)
        self.assertTrue(torch.all(first.attention[:, :, :, 2] == 0).item())
        self.assertTrue(torch.all(first.attention[:, :, 2, :] == 0).item())

    def test_average_fusion_is_exact_masked_mean(self):
        model = self._model("average")
        mask = torch.tensor(
            [
                [True, True, False],
                [True, False, True],
                [False, True, True],
                [True, True, True],
            ]
        )
        output = model(self.tokens, mask)
        expected = (
            self.tokens * mask.unsqueeze(-1)
        ).sum(dim=1) / mask.sum(dim=1, keepdim=True)

        torch.testing.assert_close(output.fused, expected)
        self.assertIsNone(output.attention)

    def test_standard_mha_has_attention_without_score_gates(self):
        output = self._model("standard_mha")(self.tokens)

        self.assertEqual(tuple(output.attention.shape), (4, 3, 3, 3))
        self.assertIsNone(output.input_gate)
        self.assertIsNone(output.ffn_input_gate)

    def test_mha_adaptive_ffn_is_separate_intervention(self):
        output = self._model("mha_adaptive_ffn")(self.tokens)

        self.assertEqual(tuple(output.attention.shape), (4, 3, 3, 3))
        self.assertIsNone(output.input_gate)
        self.assertIsNotNone(output.ffn_input_gate)

    def test_learned_readout_is_masked_and_normalized(self):
        model = self._model("gatedprov", readout_type="learned_attention")
        mask = torch.tensor(
            [[True, True, False]] * self.tokens.shape[0], dtype=torch.bool
        )
        output = model(self.tokens, mask)

        self.assertEqual(tuple(output.readout_weights.shape), (4, 3))
        self.assertTrue(torch.all(output.readout_weights[:, 2] == 0).item())
        torch.testing.assert_close(
            output.readout_weights.sum(dim=-1), torch.ones(4)
        )
        expected = (
            output.tokens * output.readout_weights.unsqueeze(-1)
        ).sum(dim=1)
        torch.testing.assert_close(output.fused, expected)

    def test_post_softmax_scalar_gate_is_row_normalized(self):
        output = self._model("post_softmax_scalar_gate")(self.tokens)

        self.assertEqual(tuple(output.post_softmax_gate.shape), (3, 3))
        torch.testing.assert_close(
            output.attention.sum(dim=-1), torch.ones((4, 3, 3))
        )
        self.assertIsNone(output.input_gate)

    def test_static_stgan_uses_spatial_and_temporal_tokens(self):
        output = self._model("static_stgan")(self.tokens)

        self.assertEqual(tuple(output.fused.shape), (4, 12))
        self.assertEqual(tuple(output.tokens.shape), (4, 2, 12))
        self.assertEqual(tuple(output.attention.shape), (4, 3, 2, 2))
        self.assertIsNone(output.input_gate)
        self.assertIsNone(output.ffn_input_gate)

    def test_gate_ablation_and_standard_ffn(self):
        output = self._model(
            "gatedprov",
            use_input_gate=False,
            use_memory_gate=False,
            use_output_gate=False,
            adaptive_feedforward=False,
        )(self.tokens)

        torch.testing.assert_close(output.input_gate, torch.zeros_like(output.input_gate))
        torch.testing.assert_close(output.memory_gate, torch.zeros_like(output.memory_gate))
        torch.testing.assert_close(output.output_gate, torch.ones_like(output.output_gate))
        self.assertIsNone(output.ffn_input_gate)

    def test_fusion_backpropagates_through_attention_and_gates(self):
        model = self._model("gatedprov")
        output = model(self.tokens)
        output.fused.square().mean().backward()

        self.assertIsNotNone(model.query.weight.grad)
        self.assertIsNotNone(model.score_gate.alpha_beta_logits.grad)
        self.assertGreater(
            float(model.score_gate.alpha_beta_logits.grad.abs().sum().item()), 0.0
        )

    def test_rejects_node_with_no_available_view(self):
        mask = torch.ones((4, 3), dtype=torch.bool)
        mask[1] = False
        with self.assertRaisesRegex(ValueError, "at least one view"):
            self._model("gatedprov")(self.tokens, mask)


if __name__ == "__main__":
    unittest.main()
