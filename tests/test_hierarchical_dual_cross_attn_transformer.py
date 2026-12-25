"""Unit tests for Hierarchical Dual 1-Query Cross-Attention Transformer model."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from data.task import validate_experiment
from model.hierarchical_dual_cross_attn_transformer import (
    GatedFusion,
    LearnableQueryToken,
    NibbleCrossAttnTokenizer,
    TemporalPositionalEmbedding,
    TemporalQueryToken,
    build_hierarchical_dual_cross_attn_transformer,
    parameter_counts,
)
from utils.eval_reporting import compute_model_complexity


def test_transformer_like_dual_cross_attn_structure():
    """Verify both spatial and temporal blocks have 1-query cross-attn + Dropout + LN + FFN + LN, no GRU."""
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
    )
    layer_types = {type(layer).__name__ for layer in model.layers}
    forbidden = {"GRU", "LSTM", "TimeDistributed", "AttentionPooling1D", "Functional"}
    assert layer_types.isdisjoint(forbidden), f"Unexpected layers: {layer_types & forbidden}"

    required_names = {
        "nibble_tokenizer",
        "spatial_query_token",
        "spatial_cross_attn",
        "spatial_cross_attn_dropout",
        "spatial_ln1",
        "spatial_ffn1",
        "spatial_ffn_dropout",
        "spatial_ffn2",
        "spatial_ln2",
        "squeeze_spatial_query",
        "gated_fusion",
        "temporal_pos_embed",
        "temporal_query_token",
        "temporal_cross_attn",
        "temporal_cross_attn_dropout",
        "temporal_ln1",
        "temporal_ffn1",
        "temporal_ffn_dropout",
        "temporal_ffn2",
        "temporal_ln2",
        "squeeze_temporal_query",
        "classification_head",
    }
    assert required_names.issubset({layer.name for layer in model.layers})

    # Verify no residual add to constant query tokens before ln1
    assert model.get_layer("spatial_ln1").input is model.get_layer(
        "spatial_cross_attn_dropout"
    ).output
    assert model.get_layer("temporal_ln1").input is model.get_layer(
        "temporal_cross_attn_dropout"
    ).output

    # Verify temporal_ln2 feeds squeeze_temporal_query -> classification_head
    assert model.get_layer("squeeze_temporal_query").input is model.get_layer(
        "temporal_ln2"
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
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
    )
    counts = parameter_counts(model)
    per_layer_sum = sum(layer.count_params() for layer in model.layers)

    # Base minimal dual cross-attn: 4631
    # Spatial block additions: ln1 (32) + ffn1 (16*32+32=544) + ffn2 (32*16+16=528) + ln2 (32) = 1136
    # Temporal block additions: ln1 (32) + ffn1 (544) + ffn2 (528) + ln2 (32) = 1136
    expected_total = 4631 + 1136 + 1136
    assert expected_total == 6903
    assert model.count_params() == expected_total
    assert per_layer_sum == expected_total
    assert counts["total_parameters"] == expected_total
    assert counts["trainable_parameters"] == expected_total
    assert counts["non_trainable_parameters"] == 0


def test_flops_profiling_includes_all_einsum_and_activations():
    """Verify FLOPs profiling counts spatial & temporal Einsum ops and activations with zero skipped."""
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
    )
    complexity = compute_model_complexity(model)
    breakdown = complexity["flops_breakdown"]

    assert complexity["flops"] is not None
    assert breakdown is not None
    assert breakdown["uncounted_einsum_ops"] == []

    # Exact Einsum FLOPs (2 * MACs), same as minimal dual cross-attn
    spatial_einsum = 32768 + 622592 + 622592 + 38912 + 38912 + 32768
    temporal_einsum = 512 + 32768 + 32768 + 2048 + 2048 + 512
    assert breakdown["einsum"] == spatial_einsum + temporal_einsum

    # Activations:
    # GatedFusion: 2x Tanh + 1x Sigmoid on [1, 64, 16] = 3 * 1024 * 4 = 12,288
    # Spatial block: 2x LayerNorm Rsqrt on [1, 64, 1, 1] = 128; 1x ReLU on [1, 64, 1, 32] = 2,048
    # Temporal block: 2x LayerNorm Rsqrt on [1, 1, 1] = 2; 1x ReLU on [1, 1, 32] = 32
    expected_activations = 12288 + 128 + 2048 + 2 + 32
    assert breakdown["activations"] == expected_activations
    assert complexity["flops"] == (
        breakdown["tf_profiler"] + breakdown["einsum"] + breakdown["activations"]
    )


def test_forward_gradient_and_serialization():
    """Verify forward pass, gradient flow to all trainable weights, and .keras round-trip."""
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=12,
        num_features=5,
        num_classes=4,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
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
        save_path = Path(tmp_dir) / "hierarchical_dual_cross_attn_transformer.keras"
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


def test_attention_signal_not_drowned_by_constant_query():
    """Ensure LayerNorm(attn) preserves strong across-sample variation at init."""
    tf.random.set_seed(42)
    rng = np.random.default_rng(42)
    model = build_hierarchical_dual_cross_attn_transformer(
        window_size=16,
        num_features=5,
        num_classes=4,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.1,
    )
    x_tok = tf.constant(rng.integers(0, 16, size=(32, 16, 19)), dtype=tf.int32)
    x_feat = tf.constant(rng.normal(0.0, 1.0, size=(32, 16, 5)), dtype=tf.float32)

    probe = keras.Model(
        model.inputs,
        [model.get_layer("spatial_ln1").output, model.get_layer("temporal_ln1").output],
    )
    s_ln1, t_ln1 = probe([x_tok, x_feat], training=False)
    # Without constant query residual, across-sample std should be substantial
    # (before the fix: ~0.03 spatial, ~0.10 temporal due to query dominating LayerNorm).
    assert float(np.mean(np.std(s_ln1.numpy(), axis=0))) > 0.25
    assert float(np.mean(np.std(t_ln1.numpy(), axis=0))) > 0.15


def test_task_contract_registration():
    """Verify hierarchical_dual_cross_attn_transformer is registered in task contract."""
    schema = validate_experiment(
        {
            "split": {"unit": "window"},
            "prepare": {"label_schema": "CANMIRGU"},
            "dataset": {"variant": "extended"},
        },
        "hierarchical_dual_cross_attn_transformer",
    )
    assert schema["num_classes"] == 7
