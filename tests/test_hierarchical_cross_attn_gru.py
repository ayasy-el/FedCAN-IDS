"""Unit tests for Hierarchical 1-Query Cross-Attention Transformer-GRU."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from data.task import validate_experiment
from model.hierarchical_cross_attn_gru import (
    AttentionPooling1D,
    GatedFusion,
    LearnableQueryToken,
    NibbleCrossAttnTokenizer,
    build_hierarchical_cross_attn_gru,
    parameter_counts,
)
from model.hierarchical_transformer_gru import build_hierarchical_transformer_gru
from utils.eval_reporting import compute_model_complexity


def test_nibble_cross_attn_tokenizer_shapes():
    """Verify NibbleCrossAttnTokenizer embeds [B, W, 19] nibbles without [CLS]."""
    tok = NibbleCrossAttnTokenizer(d_model=16)
    dummy = tf.constant(
        np.random.randint(0, 16, size=(2, 10, 19)),
        dtype=tf.int32,
    )
    out = tok(dummy)
    assert out.shape == (2, 10, 19, 16)


def test_learnable_query_token_shape():
    """Verify LearnableQueryToken produces [B, W, 1, d_model]."""
    query_layer = LearnableQueryToken(d_model=16)
    kv = tf.random.normal((3, 10, 19, 16))
    q = query_layer(kv)
    assert q.shape == (3, 10, 1, 16)


def test_direct_1x19_cross_attention_without_time_distributed():
    """Verify frame attention operates directly on [B, W, 19] with 1x19 scores and no TimeDistributed."""
    model = build_hierarchical_cross_attn_gru(
        window_size=20,
        num_features=5,
        num_classes=6,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden_size=32,
    )
    layer_types = [type(layer).__name__ for layer in model.layers]
    assert "TimeDistributed" not in layer_types

    tokenizer_layer = model.get_layer("nibble_tokenizer")
    query_layer = model.get_layer("query_token")
    cross_attn_layer = model.get_layer("spatial_cross_attn")

    sample_tokens = tf.constant(
        np.random.randint(0, 16, size=(2, 20, 19)), dtype=tf.int32
    )
    kv = tokenizer_layer(sample_tokens)
    q = query_layer(kv)
    attn_out, attn_scores = cross_attn_layer(
        query=q, value=kv, key=kv, return_attention_scores=True
    )
    assert attn_out.shape == (2, 20, 1, 16)
    assert attn_scores.shape == (2, 20, 2, 1, 19)
    np.testing.assert_allclose(
        tf.reduce_sum(attn_scores, axis=-1).numpy(),
        np.ones((2, 20, 2, 1)),
        atol=1e-5,
    )


def test_hierarchical_cross_attn_gru_forward_pass_shapes():
    """Verify end-to-end output shape and valid probability distribution."""
    window_size = 20
    num_features = 5
    num_classes = 6
    batch_size = 4

    model = build_hierarchical_cross_attn_gru(
        window_size=window_size,
        num_features=num_features,
        num_classes=num_classes,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )

    dummy_tokens = np.random.randint(
        0, 16, size=(batch_size, window_size, 19), dtype=np.int32
    )
    dummy_features = np.random.uniform(
        0.0, 1.0, size=(batch_size, window_size, num_features)
    ).astype(np.float32)

    outputs = model([dummy_tokens, dummy_features], training=False)
    assert outputs.shape == (batch_size, num_classes)

    row_sums = tf.reduce_sum(outputs, axis=-1).numpy()
    np.testing.assert_allclose(row_sums, np.ones(batch_size), atol=1e-5)

    counts = parameter_counts(model)
    assert counts["total_parameters"] > 0
    assert counts["non_trainable_parameters"] == 0


def test_hierarchical_cross_attn_gru_gradient_step():
    """Verify end-to-end backpropagation updates all trainable weights including learnable query."""
    model = build_hierarchical_cross_attn_gru(
        window_size=10,
        num_features=5,
        num_classes=3,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden_size=16,
    )
    optimizer = keras.optimizers.Adam(learning_rate=0.01)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()

    x_tok = tf.constant(
        np.random.randint(0, 16, size=(2, 10, 19)), dtype=tf.int32
    )
    x_feat = tf.constant(
        np.random.uniform(0.0, 1.0, size=(2, 10, 5)), dtype=tf.float32
    )
    y_true = tf.constant([0, 2], dtype=tf.int32)

    initial_weights = {w.name: w.numpy().copy() for w in model.trainable_weights}

    with tf.GradientTape() as tape:
        preds = model([x_tok, x_feat], training=True)
        loss = loss_fn(y_true, preds)

    grads = tape.gradient(loss, model.trainable_weights)
    assert all(g is not None for g in grads)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))

    updated_weights = {w.name: w.numpy() for w in model.trainable_weights}
    query_weight_names = [n for n in initial_weights if "query_token_weight" in n]
    assert len(query_weight_names) == 1
    assert not np.allclose(
        initial_weights[query_weight_names[0]],
        updated_weights[query_weight_names[0]],
    ), "Learnable query token should update during training"


def test_hierarchical_cross_attn_gru_serialization():
    """Verify that model saves to and loads from .keras format cleanly."""
    model = build_hierarchical_cross_attn_gru(
        window_size=10,
        num_features=5,
        num_classes=4,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=16,
    )
    dummy_tok = np.random.randint(0, 16, size=(2, 10, 19), dtype=np.int32)
    dummy_feat = np.random.uniform(0.0, 1.0, size=(2, 10, 5)).astype(np.float32)

    pred_before = model([dummy_tok, dummy_feat], training=False).numpy()

    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / "hierarchical_cross_attn_gru.keras"
        model.save(str(save_path))

        custom_objects = {
            "LearnableQueryToken": LearnableQueryToken,
            "NibbleCrossAttnTokenizer": NibbleCrossAttnTokenizer,
            "AttentionPooling1D": AttentionPooling1D,
            "GatedFusion": GatedFusion,
        }
        loaded = keras.models.load_model(
            str(save_path), custom_objects=custom_objects
        )
        pred_after = loaded([dummy_tok, dummy_feat], training=False).numpy()

        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)


def test_total_flops_reduction_vs_baseline():
    """Verify full-model FLOPs drop substantially (>50%) compared to self-attention baseline."""
    baseline = build_hierarchical_transformer_gru(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )
    cross_attn = build_hierarchical_cross_attn_gru(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )

    base_flops = compute_model_complexity(baseline)["flops"]
    new_flops = compute_model_complexity(cross_attn)["flops"]

    assert base_flops is not None and new_flops is not None
    reduction = 1.0 - (new_flops / base_flops)
    assert reduction >= 0.50, (
        f"Expected >=50% total FLOPs reduction, got {reduction:.2%} "
        f"(base={base_flops}, new={new_flops})"
    )


def test_task_contract_registration():
    """Verify hierarchical_cross_attn_gru is registered in task contract."""
    schema = validate_experiment(
        {
            "split": {"unit": "window"},
            "prepare": {"label_schema": "CANMIRGU"},
            "dataset": {"variant": "extended"},
        },
        "hierarchical_cross_attn_gru",
    )
    assert schema["num_classes"] == 7
