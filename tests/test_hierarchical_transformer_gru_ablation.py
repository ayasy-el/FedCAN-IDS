"""Unit tests for Hierarchical Transformer-GRU ablation variants (A, B, C)."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from model.hierarchical_transformer_gru_ablation import (
    AttentionPooling1D,
    CLSToken,
    ExtractCLS,
    NibbleFrameTokenizer,
    ablation_input_key,
    ablation_model_name,
    build_hierarchical_transformer_gru_ablation,
    parameter_counts,
)


def _dummy_input(variant: str, batch_size: int = 4, window_size: int = 20, num_features: int = 5):
    if variant == "C":
        return np.random.uniform(
            0.0, 1.0, size=(batch_size, window_size, num_features)
        ).astype(np.float32)
    return np.random.randint(
        0, 16, size=(batch_size, window_size, 19), dtype=np.int32
    )


def test_invalid_variant_raises():
    with pytest.raises(ValueError, match="Unknown ablation variant"):
        build_hierarchical_transformer_gru_ablation("D")


@pytest.mark.parametrize(
    "variant,expected_input,expected_present,expected_absent",
    [
        (
            "A",
            "tokens_input",
            {"tokens_input", "time_distributed_frame", "temporal_attention_pool", "classification_head"},
            {"features_input", "gated_fusion", "proj_spatial", "proj_features", "gru", "temporal_mha", "temporal_ln"},
        ),
        (
            "B",
            "tokens_input",
            {"tokens_input", "time_distributed_frame", "proj_spatial", "gru", "temporal_mha", "temporal_ln", "temporal_attention_pool", "classification_head"},
            {"features_input", "gated_fusion", "proj_features"},
        ),
        (
            "C",
            "features_input",
            {"features_input", "proj_features", "gru", "temporal_mha", "temporal_ln", "temporal_attention_pool", "classification_head"},
            {"tokens_input", "time_distributed_frame", "gated_fusion", "proj_spatial"},
        ),
    ],
)
def test_variant_structure_and_naming(
    variant, expected_input, expected_present, expected_absent
):
    model = build_hierarchical_transformer_gru_ablation(
        variant=variant,
        window_size=64,
        num_features=5,
        num_classes=7,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.2,
        gru_hidden_size=32,
    )
    assert model.name == ablation_model_name(variant)
    assert ablation_input_key(variant) == expected_input
    layer_names = {layer.name for layer in model.layers}
    assert expected_present.issubset(layer_names)
    assert expected_absent.isdisjoint(layer_names)
    assert model.get_layer("temporal_attention_pool").units == 32


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_variant_forward_gradient_and_serialization(variant):
    window_size = 10
    num_features = 5
    num_classes = 4
    batch_size = 2

    model = build_hierarchical_transformer_gru_ablation(
        variant=variant,
        window_size=window_size,
        num_features=num_features,
        num_classes=num_classes,
        d_model=16,
        num_heads=2,
        dim_feedforward=32,
        dropout=0.0,
        gru_hidden_size=16,
    )
    x = _dummy_input(variant, batch_size=batch_size, window_size=window_size, num_features=num_features)
    outputs = model(x, training=False)
    assert outputs.shape == (batch_size, num_classes)
    np.testing.assert_allclose(
        tf.reduce_sum(outputs, axis=-1).numpy(), np.ones(batch_size), atol=1e-5
    )

    counts = parameter_counts(model)
    assert counts["total_parameters"] == model.count_params()
    assert counts["non_trainable_parameters"] == 0

    optimizer = keras.optimizers.Adam(learning_rate=0.01)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    y_true = tf.constant([0, 3], dtype=tf.int32)
    initial_weights = [w.numpy().copy() for w in model.trainable_weights]

    with tf.GradientTape() as tape:
        preds = model(tf.constant(x), training=True)
        loss = loss_fn(y_true, preds)
    grads = tape.gradient(loss, model.trainable_weights)
    assert all(g is not None for g in grads)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    assert any(
        not np.allclose(init, upd.numpy())
        for init, upd in zip(initial_weights, model.trainable_weights)
    )

    pred_before = model(x, training=False).numpy()
    with tempfile.TemporaryDirectory() as tmp_dir:
        save_path = Path(tmp_dir) / f"{ablation_model_name(variant)}.keras"
        model.save(str(save_path))
        custom_objects = {
            "CLSToken": CLSToken,
            "ExtractCLS": ExtractCLS,
            "NibbleFrameTokenizer": NibbleFrameTokenizer,
            "AttentionPooling1D": AttentionPooling1D,
        }
        loaded = keras.models.load_model(str(save_path), custom_objects=custom_objects)
        pred_after = loaded(x, training=False).numpy()
        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)
