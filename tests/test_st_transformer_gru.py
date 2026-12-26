"""Unit tests for Spatio-Temporal Transformer-GRU (st_transformer_gru) model."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from data.task import validate_experiment
from model.st_transformer_gru import (
    CLSToken,
    ExtractCLS,
    GatedFusion,
    NibbleFrameTokenizer,
    build_st_transformer_gru,
    parameter_counts,
)


def test_structure_and_parameter_counts():
    """Verify spatial Transformer + GatedFusion + GRU(return_sequences=False) + Dense."""
    model = build_st_transformer_gru(
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )
    layer_names = {layer.name for layer in model.layers}
    assert "spatial_transformer" in layer_names
    assert "gated_fusion" in layer_names
    assert "gru" in layer_names
    assert "classification_head" in layer_names
    assert "temporal_mha" not in layer_names
    assert "temporal_attention_pool" not in layer_names

    assert model.get_layer("gru").return_sequences is False
    assert model.get_layer("classification_head").input is model.get_layer("gru").output

    counts = parameter_counts(model)
    assert counts["total_parameters"] == 8567
    assert counts["trainable_parameters"] == 8567
    assert counts["non_trainable_parameters"] == 0


def test_forward_gradient_and_serialization():
    """Verify forward pass, gradient step, and .keras save/load round-trip."""
    model = build_st_transformer_gru(
        window_size=12,
        num_features=5,
        num_classes=4,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )
    x_tok = tf.constant(np.random.randint(0, 16, size=(2, 12, 19)), dtype=tf.int32)
    x_feat = tf.constant(np.random.uniform(0.0, 1.0, size=(2, 12, 5)), dtype=tf.float32)
    y_true = tf.constant([0, 3], dtype=tf.int32)

    out = model([x_tok, x_feat], training=False)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(tf.reduce_sum(out, axis=-1).numpy(), np.ones(2), atol=1e-5)

    optimizer = keras.optimizers.Adam(learning_rate=0.01)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    with tf.GradientTape() as tape:
        preds = model([x_tok, x_feat], training=True)
        loss = loss_fn(y_true, preds)
    grads = tape.gradient(loss, model.trainable_weights)
    assert all(g is not None for g in grads)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))

    pred_before = model([x_tok, x_feat], training=False).numpy()
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / "st_transformer_gru.keras"
        model.save(str(save_path))
        custom_objects = {
            "CLSToken": CLSToken,
            "ExtractCLS": ExtractCLS,
            "NibbleFrameTokenizer": NibbleFrameTokenizer,
            "GatedFusion": GatedFusion,
        }
        loaded = keras.models.load_model(
            str(save_path), custom_objects=custom_objects, compile=False
        )
        pred_after = loaded([x_tok, x_feat], training=False).numpy()
        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)


def test_task_contract_registration():
    """Verify st_transformer_gru is registered in task contract."""
    schema = validate_experiment(
        {
            "split": {"unit": "window"},
            "prepare": {"label_schema": "CANMIRGU"},
            "dataset": {"variant": "extended"},
        },
        "st_transformer_gru",
    )
    assert schema["num_classes"] == 7
