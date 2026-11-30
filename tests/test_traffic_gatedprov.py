from __future__ import annotations

import torch

from data.traffic_graph_adapter import TrafficWindow
from models.advanced_structural_encoder import DRRGMAE, DRRGMAEConfig
from models.dual_timescale_tgn import DHTTGN, DHTTGNConfig
from models.dynamic_consistency import DynamicConsistencyConfig
from models.gated_fusion import GatedFusionConfig
from models.traffic_gatedprov import (
    FlowAttributeConfig,
    TrafficGatedProv,
    TrafficGatedProvConfig,
    TrafficGatedProvLoss,
    TrafficLossConfig,
)


def make_window() -> TrafficWindow:
    src = torch.tensor([0, 1, 0, 2], dtype=torch.long)
    dst = torch.tensor([3, 4, 4, 3], dtype=torch.long)
    global_ids = torch.tensor([2, 5, 7, 12, 14], dtype=torch.long)
    return TrafficWindow(
        dataset="synthetic",
        window_id="window_000000",
        src=src,
        dst=dst,
        global_src=global_ids[src],
        global_dst=global_ids[dst],
        timestamp=torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64),
        edge_type=torch.tensor([0, 1, 2, 1], dtype=torch.long),
        flow_features=torch.randn(4, 6),
        target=torch.tensor([0.0, 1.0, 0.0, 1.0]),
        normal_count=torch.tensor([2.0, 0.0, 1.0, 1.0]),
        attack_count=torch.tensor([0.0, 3.0, 0.0, 2.0]),
        node_type=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
        global_node_ids=global_ids,
    )


def test_drr_gmae_shapes_and_masked_relation_is_hidden() -> None:
    torch.manual_seed(3)
    model = DRRGMAE(
        DRRGMAEConfig(
            num_node_types=2,
            num_event_types=3,
            hidden_dim=16,
            output_dim=16,
            node_type_embedding_dim=8,
            edge_type_embedding_dim=8,
            heads=4,
            layers=2,
            dropout=0.0,
        )
    ).eval()
    window = make_window()
    masked = torch.ones(window.num_edges, dtype=torch.bool)
    first = model(
        window.node_type, window.edge_index, window.edge_type,
        masked_edge_mask=masked,
    )
    changed_type = (window.edge_type + 1) % 3
    second = model(
        window.node_type, window.edge_index, changed_type,
        masked_edge_mask=masked,
    )
    assert first.embedding.shape == (window.num_nodes, 16)
    assert first.edge_type_logits.shape == (window.num_edges, 3)
    assert first.scale_weights.shape == (window.num_nodes, 3)
    assert torch.allclose(first.embedding, second.embedding)
    assert torch.allclose(first.edge_type_logits, second.edge_type_logits)


def test_dht_tgn_pre_event_prediction_and_block_causality() -> None:
    torch.manual_seed(5)
    config = DHTTGNConfig(
        num_node_types=2,
        num_event_types=3,
        edge_feature_dim=6,
        memory_dim=16,
        message_dim=16,
        time_dim=8,
        event_type_embedding_dim=8,
        feature_embedding_dim=8,
        output_dim=16,
        block_size=2,
        bptt_blocks=1,
        dropout=0.0,
    )
    model = DHTTGN(config).eval()
    window = make_window()
    src_type = window.node_type[window.src]
    dst_type = window.node_type[window.dst]
    first = model(
        window.global_src,
        window.global_dst,
        src_type,
        dst_type,
        window.edge_type,
        window.timestamp,
        window.flow_features,
        window.global_node_ids,
    )
    changed_features = window.flow_features.clone()
    changed_features[2:] += 100.0
    second = model(
        window.global_src,
        window.global_dst,
        src_type,
        dst_type,
        window.edge_type,
        window.timestamp,
        changed_features,
        window.global_node_ids,
    )
    assert torch.allclose(first.event_embedding[:2], second.event_embedding[:2])
    changed_relation = window.edge_type.clone()
    changed_relation[:2] = (changed_relation[:2] + 1) % 3
    third = model(
        window.global_src,
        window.global_dst,
        src_type,
        dst_type,
        changed_relation,
        window.timestamp,
        window.flow_features,
        window.global_node_ids,
    )
    # The auxiliary head predicts before observing the current relation.
    assert torch.allclose(first.edge_type_logits[:2], third.edge_type_logits[:2])


def test_traffic_gatedprov_forward_loss_and_gradients() -> None:
    torch.manual_seed(7)
    window = make_window()
    dimension = 16
    model = TrafficGatedProv(
        TrafficGatedProvConfig(
            attribute=FlowAttributeConfig(6, dimension, 4, 24, 0.0),
            structural=DRRGMAEConfig(
                2, 3, dimension, dimension, 8, 8, 4, 2, 0.0
            ),
            causal=DHTTGNConfig(
                num_node_types=2,
                num_event_types=3,
                edge_feature_dim=6,
                memory_dim=16,
                message_dim=16,
                time_dim=8,
                event_type_embedding_dim=8,
                feature_embedding_dim=8,
                output_dim=dimension,
                block_size=2,
                bptt_blocks=1,
                dropout=0.0,
            ),
            fusion=GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=4,
                dropout=0.0,
                fusion_type="gatedprov",
            ),
            classifier_hidden_dim=12,
            classifier_dropout=0.0,
        )
    )
    feature_mask = torch.zeros_like(window.flow_features, dtype=torch.bool)
    feature_mask[:, 0] = True
    node_mask = torch.tensor([True, False, False, False, False])
    edge_mask = torch.tensor([True, False, True, False])
    output = model(
        window,
        masked_feature_mask=feature_mask,
        masked_node_mask=node_mask,
        masked_edge_mask=edge_mask,
    )
    loss = TrafficGatedProvLoss(
        TrafficLossConfig(positive_weight=1.0)
    )(output, window)
    loss.total.backward()
    assert output.logits.shape == (window.num_edges,)
    assert output.view_embeddings.shape == (window.num_edges, 3, dimension)
    assert output.attention is not None
    assert output.attention.shape == (window.num_edges, 4, 3, 3)
    assert torch.isfinite(loss.total)
    assert model.classifier[0].weight.grad is not None


def test_dynamic_consistency_fusion_is_explainable_and_trainable() -> None:
    torch.manual_seed(11)
    window = make_window()
    dimension = 16
    model = TrafficGatedProv(
        TrafficGatedProvConfig(
            attribute=FlowAttributeConfig(6, dimension, 4, 24, 0.0),
            structural=DRRGMAEConfig(
                2, 3, dimension, dimension, 8, 8, 4, 2, 0.0
            ),
            causal=DHTTGNConfig(
                num_node_types=2,
                num_event_types=3,
                edge_feature_dim=6,
                memory_dim=16,
                message_dim=16,
                time_dim=8,
                event_type_embedding_dim=8,
                feature_embedding_dim=8,
                output_dim=dimension,
                block_size=2,
                bptt_blocks=1,
                dropout=0.0,
            ),
            fusion=GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=4,
                dropout=0.0,
                fusion_type="dynamic_gatedprov",
                readout_type="learned_attention",
            ),
            classifier_hidden_dim=12,
            classifier_dropout=0.0,
            dynamic_consistency=DynamicConsistencyConfig(
                dimension=dimension,
                hidden_dim=12,
            ),
        )
    )
    output = model(window)
    assert output.dynamic_consistency is not None
    assert output.dynamic_consistency.reliability.shape == (window.num_edges, 3)
    assert output.view_contribution is not None
    assert output.view_contribution.shape == (window.num_edges, 3)
    assert torch.allclose(
        output.view_contribution.sum(dim=1),
        torch.ones(window.num_edges),
        atol=1.0e-5,
    )
    loss = TrafficGatedProvLoss(
        TrafficLossConfig(
            positive_weight=1.0,
            lambda_dynamic_consistency=0.05,
            lambda_reliability=0.05,
        )
    )(output, window)
    loss.total.backward()
    assert torch.isfinite(loss.dynamic_consistency)
    assert torch.isfinite(loss.reliability)
    assert model.consistency_controller is not None
    assert (
        model.consistency_controller.quality_estimator[0].weight.grad is not None
    )


def test_raw_feature_expert_and_multiclass_auxiliary_are_trainable() -> None:
    torch.manual_seed(17)
    base = make_window()
    window = TrafficWindow(
        **{
            **base.__dict__,
            "class_counts": torch.tensor(
                [
                    [2.0, 0.0, 0.0],
                    [0.0, 2.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                ]
            ),
        }
    )
    dimension = 16
    model = TrafficGatedProv(
        TrafficGatedProvConfig(
            attribute=FlowAttributeConfig(6, dimension, 4, 24, 0.0),
            structural=DRRGMAEConfig(
                2, 3, dimension, dimension, 8, 8, 4, 2, 0.0
            ),
            causal=DHTTGNConfig(
                num_node_types=2,
                num_event_types=3,
                edge_feature_dim=6,
                memory_dim=16,
                message_dim=16,
                time_dim=8,
                event_type_embedding_dim=8,
                feature_embedding_dim=8,
                output_dim=dimension,
                block_size=2,
                bptt_blocks=1,
                dropout=0.0,
            ),
            fusion=GatedFusionConfig(
                dimension=dimension,
                num_views=3,
                num_heads=4,
                dropout=0.0,
                fusion_type="gatedprov",
            ),
            classifier_hidden_dim=12,
            classifier_dropout=0.0,
            raw_expert_hidden_dim=24,
            raw_expert_bins=5,
            raw_expert_num_classes=3,
            raw_expert_additive_interactions=True,
        )
    )
    output = model(window)
    loss = TrafficGatedProvLoss(
        TrafficLossConfig(
            positive_weight=1.0,
            lambda_raw_expert=0.2,
            lambda_raw_multiclass=0.3,
        )
    )(output, window)
    loss.total.backward()
    assert output.raw_logits is not None
    assert output.raw_multiclass_logits is not None
    assert output.raw_multiclass_logits.shape == (window.num_edges, 3)
    assert torch.isfinite(loss.raw_expert)
    assert torch.isfinite(loss.raw_multiclass)
    assert model.raw_expert is not None
    assert model.raw_expert.input_projection[0].weight.grad is not None
    assert model.raw_multiclass_head is not None
    assert model.raw_multiclass_head.weight.grad is not None
