"""Unit tests for Hierarchical Dual 1-Query Cross-Attention model."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from data.task import validate_experiment
from model.hierarchical_dual_cross_attn import (
    GatedFusion,
    LearnableQueryToken,
    NibbleCrossAttnTokenizer,
    TemporalPositionalEmbedding,
    TemporalQueryToken,
    build_hierarchical_dual_cross_attn,
    parameter_counts,
)
from utils.eval_reporting import compute_model_complexity


def test_minimal_architecture_no_extra_layers():
    """Verify no GRU, Dropout, LayerNorm, TimeDistributed, FFN, or AttentionPooling exist."""
    model = build_hierarchical_dual_cross_attn(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
    )
    layer_types = {type(layer).__name__ for layer in model.layers}
    forbidden = {
        "GRU",
        "LSTM",
        "Dropout",
        "LayerNormalization",
        "TimeDistributed",
        "AttentionPooling1D",
        "Functional",
    }
    assert layer_types.isdisjoint(forbidden), f"Unexpected layers: {layer_types & forbidden}"

    # Verify temporal_cross_attn feeds directly into reshape -> classification_head
    assert model.get_layer("squeeze_temporal_query").input is model.get_layer(
        "temporal_cross_attn"
    ).output
    assert model.get_layer("classification_head").input is model.get_layer(
        "squeeze_temporal_query"
    ).output

    # Verify exact spatial (1x19) and temporal (1x64) cross-attention score shapes
    sample_tok = tf.constant(np.random.randint(0, 16, size=(2, 64, 19)), dtype=tf.int32)
    s_kv = model.get_layer("nibble_tokenizer")(sample_tok)
    s_q = model.get_layer("spatial_query_token")(s_kv)
    s_out, s_scores = model.get_layer("spatial_cross_attn")(
        query=s_q, key=s_kv, value=s_kv, return_attention_scores=True
    )
    assert s_out.shape == (2, 64, 1, 16)
    assert s_scores.shape == (2, 64, 2, 1, 19)

    t_kv = model.get_layer("temporal_pos_embed")(tf.random.normal((2, 64, 16)))
    t_q = model.get_layer("temporal_query_token")(t_kv)
    t_out, t_scores = model.get_layer("temporal_cross_attn")(
        query=t_q, key=t_kv, value=t_kv, return_attention_scores=True
    )
    assert t_out.shape == (2, 1, 16)
    assert t_scores.shape == (2, 2, 1, 64)


def test_parameter_counts_exact_and_no_skipped_layers():
    """Verify every layer's parameters are counted accurately with zero mismatch."""
    model = build_hierarchical_dual_cross_attn(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
    )
    counts = parameter_counts(model)
    per_layer_sum = sum(layer.count_params() for layer in model.layers)

    # Expected breakdown (window=64, feat=5, classes=7, d=16, heads=2):
    # nibble_tokenizer: 16*16 + 19*16 = 560
    # spatial_query_token: 16
    # spatial_cross_attn: 4 * (16*16 + 16) = 1088
    # gated_fusion: (16*16+16) + (5*16+16) + (21*16+16) = 272 + 96 + 352 = 720
    # temporal_pos_embed: 64*16 = 1024
    # temporal_query_token: 16
    # temporal_cross_attn: 4 * (16*16 + 16) = 1088
    # classification_head: 16*7 + 7 = 119
    expected_total = 560 + 16 + 1088 + 720 + 1024 + 16 + 1088 + 119
    assert expected_total == 4631
    assert model.count_params() == expected_total
    assert per_layer_sum == expected_total
    assert counts["total_parameters"] == expected_total
    assert counts["trainable_parameters"] == expected_total
    assert counts["non_trainable_parameters"] == 0


def test_flops_profiling_includes_all_einsum_and_activations():
    """Verify FLOPs profiling counts spatial & temporal Einsum ops and activations with zero skipped."""
    model = build_hierarchical_dual_cross_attn(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
    )
    complexity = compute_model_complexity(model)
    breakdown = complexity["flops_breakdown"]

    assert complexity["flops"] is not None
    assert breakdown is not None
    assert breakdown["uncounted_einsum_ops"] == []

    # Exact Einsum FLOPs (2 * MACs):
    # spatial (W=64, d=16, h=2, k=8):
    #   Q: 2*64*1*16*16 = 32,768
    #   K: 2*64*19*16*16 = 622,592
    #   V: 2*64*19*16*16 = 622,592
    #   Q@K^T: 2*64*2*1*19*8 = 38,912
    #   A@V:   2*64*2*1*19*8 = 38,912
    #   O:     2*64*1*16*16 = 32,768
    spatial_einsum = 32768 + 622592 + 622592 + 38912 + 38912 + 32768
    # temporal (W=64, d=16, h=2, k=8):
    #   Q: 2*1*16*16 = 512
    #   K: 2*64*16*16 = 32,768
    #   V: 2*64*16*16 = 32,768
    #   Q@K^T: 2*2*1*64*8 = 2,048
    #   A@V:   2*2*1*64*8 = 2,048
    #   O:     2*1*16*16 = 512
    temporal_einsum = 512 + 32768 + 32768 + 2048 + 2048 + 512
    expected_einsum = spatial_einsum + temporal_einsum
    assert breakdown["einsum"] == expected_einsum

    # GatedFusion activations: 2x Tanh + 1x Sigmoid on [1, 64, 16] = 3 * 1024 * 4 = 12,288
    assert breakdown["activations"] == 3 * 64 * 16 * 4
    assert complexity["flops"] == (
        breakdown["tf_profiler"] + breakdown["einsum"] + breakdown["activations"]
    )


def test_forward_gradient_and_serialization():
    """Verify forward pass, gradient flow to all trainable weights, and .keras round-trip."""
    model = build_hierarchical_dual_cross_attn(
        window_size=12,
        num_features=5,
        num_classes=4,
        d_model=16,
        num_heads=2,
    )
    x_tok = tf.constant(np.random.randint(0, 16, size=(2, 12, 19)), dtype=tf.int32)
    x_feat = tf.constant(np.random.uniform(0.0, 1.0, size=(2, 12, 5)), dtype=tf.float32)
    y_true = tf.constant([0, 3], dtype=tf.int32)

    out = model([x_tok, x_feat], training=False)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(tf.reduce_sum(out, axis=-1).numpy(), np.ones(2), atol=1e-5)

    initial_weights = {w.name: w.numpy().copy() for w in model.trainable_weights}
    optimizer = keras.optimizers.Adam(learning_rate=0.01)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()

    with tf.GradientTape() as tape:
        preds = model([x_tok, x_feat], training=True)
        loss = loss_fn(y_true, preds)
    grads = tape.gradient(loss, model.trainable_weights)
    assert all(g is not None for g in grads)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))

    updated_weights = {w.name: w.numpy() for w in model.trainable_weights}
    query_names = [n for n in initial_weights if "query_token_weight" in n]
    assert len(query_names) == 2
    for qn in query_names:
        assert not np.allclose(initial_weights[qn], updated_weights[qn])

    pred_before = model([x_tok, x_feat], training=False).numpy()
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / "hierarchical_dual_cross_attn.keras"
        model.save(str(save_path))
        custom_objects = {
            "LearnableQueryToken": LearnableQueryToken,
            "NibbleCrossAttnTokenizer": NibbleCrossAttnTokenizer,
            "GatedFusion": GatedFusion,
            "TemporalPositionalEmbedding": TemporalPositionalEmbedding,
            "TemporalQueryToken": TemporalQueryToken,
        }
        loaded = keras.models.load_model(
            str(save_path), custom_objects=custom_objects, compile=False
        )
        pred_after = loaded([x_tok, x_feat], training=False).numpy()
        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)


def test_task_contract_registration():
    """Verify hierarchical_dual_cross_attn is registered in task contract."""
    schema = validate_experiment(
        {
            "split": {"unit": "window"},
            "prepare": {"label_schema": "CANMIRGU"},
            "dataset": {"variant": "extended"},
        },
        "hierarchical_dual_cross_attn",
    )
    assert schema["num_classes"] == 7
