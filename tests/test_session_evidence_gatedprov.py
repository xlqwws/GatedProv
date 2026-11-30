import unittest

import torch

from models import SessionEvidenceGatedProv, fit_quantile_evidence


class SessionEvidenceGatedProvTests(unittest.TestCase):
    def test_returns_gates_and_attention(self) -> None:
        torch.manual_seed(73)
        target = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)
        views = [torch.randn(8, dimension) for dimension in (7, 5, 6)]
        fitted = [fit_quantile_evidence(view, target, bins=4) for view in views]
        model = SessionEvidenceGatedProv(
            [7, 5, 6],
            [item[0] for item in fitted],
            [item[1] for item in fitted],
            bins=4,
            dimension=12,
            heads=3,
            dropout=0.0,
            robust_decision=True,
        ).eval()
        output = model(views)

        self.assertEqual(output.logits.shape, (8,))
        self.assertEqual(output.fused.shape, (8, 12))
        self.assertEqual(output.view_embeddings.shape, (8, 3, 12))
        self.assertEqual(output.view_logits.shape, (8, 3))
        self.assertEqual(output.attention.shape, (8, 3, 3, 3))
        self.assertEqual(output.input_gate.shape, (8, 3, 3, 3))
        self.assertEqual(output.memory_gate.shape, (8, 3, 3, 3))
        self.assertEqual(output.output_gate.shape, (8, 3, 3, 3))
        torch.testing.assert_close(
            output.fusion.view_contribution.sum(dim=1), torch.ones(8),
            atol=1.0e-6, rtol=1.0e-6,
        )

    def test_quantile_evidence_is_finite_for_empty_bins(self) -> None:
        features = torch.zeros(6, 3)
        target = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32)
        boundaries, evidence = fit_quantile_evidence(features, target, bins=8)
        self.assertEqual(boundaries.shape, (3, 7))
        self.assertEqual(evidence.shape, (3, 8))
        self.assertTrue(torch.isfinite(evidence).all().item())


if __name__ == "__main__":
    unittest.main()
