"""Ablation variants (A, B, C) of Hierarchical Spatio-Temporal Transformer-GRU.

Variant D is the full proposed model in ``model.hierarchical_transformer_gru``.

Variants:
- A (Spatial only):
    tokens_input [B, W, 19]
    -> TimeDistributed(Spatial Transformer) [B, W, d_model]
    -> AttentionPooling1D(units=gru_hidden_size) [B, d_model]
    -> Dense(num_classes, softmax)
- B (Spatial + sequential, no engineered features):
    tokens_input [B, W, 19]
    -> TimeDistributed(Spatial Transformer) [B, W, d_model]
    -> Dense(d_model, activation='tanh')  # matches GatedFusion.proj_spatial (no LN)
    -> GRU(gru_hidden_size, return_sequences=True)
    -> Temporal MHA + Dropout + Residual + LayerNorm
    -> AttentionPooling1D(units=gru_hidden_size)
    -> Dense(num_classes, softmax)
- C (Engineered features + sequential, no spatial encoder):
    features_input [B, W, num_features]
    -> Dense(d_model, activation='tanh')  # matches GatedFusion.proj_features (no LN)
    -> GRU(gru_hidden_size, return_sequences=True)
    -> Temporal MHA + Dropout + Residual + LayerNorm
    -> AttentionPooling1D(units=gru_hidden_size)
    -> Dense(num_classes, softmax)
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model.hierarchical_transformer_gru import (
    AttentionPooling1D,
    CLSToken,
    ExtractCLS,
    NibbleFrameTokenizer,
    parameter_counts,
)

VALID_VARIANTS = ("A", "B", "C")


def normalize_variant(variant: str) -> str:
    """Normalize and validate an ablation variant identifier ('A', 'B', or 'C')."""
    normalized = str(variant).strip().upper()
    if normalized not in VALID_VARIANTS:
        raise ValueError(
            f"Unknown ablation variant {variant!r}; expected one of {VALID_VARIANTS}."
        )
    return normalized


def ablation_model_name(variant: str) -> str:
    """Return canonical model name for an ablation variant."""
    return f"hierarchical_transformer_gru_ablation_{normalize_variant(variant).lower()}"


def ablation_input_key(variant: str) -> str:
    """Return the TransformerGRUDataset dict key used by the given variant."""
    normalized = normalize_variant(variant)
    return "features_input" if normalized == "C" else "tokens_input"


def _build_spatial_transformer(
    tokens_input,
    d_model: int,
    num_heads: int,
    dim_feedforward: int,
    dropout: float,
):
    """Build the TimeDistributed intra-frame Spatial Transformer matching Model D."""
    frame_in = keras.Input(shape=(19,), dtype=tf.int32, name="frame_input")

    x = NibbleFrameTokenizer(
        d_model=d_model,
        name="nibble_tokenizer",
    )(frame_in)

    key_dim = max(1, d_model // num_heads)
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        name="spatial_mha",
    )(x, x)
    attn_out = layers.Dropout(dropout, name="spatial_mha_dropout")(attn_out)
    x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln1")(x + attn_out)

    ffn = layers.Dense(dim_feedforward, activation="relu", name="spatial_ffn1")(x)
    ffn = layers.Dropout(dropout, name="spatial_ffn_dropout")(ffn)
    ffn = layers.Dense(d_model, name="spatial_ffn2")(ffn)
    x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln2")(x + ffn)

    frame_summary = ExtractCLS(name="extract_cls")(x)

    frame_module = keras.Model(
        inputs=frame_in,
        outputs=frame_summary,
        name="frame_transformer_submodule",
    )
    return layers.TimeDistributed(
        frame_module, name="time_distributed_frame"
    )(tokens_input)


def _build_temporal_block(
    seq_input,
    gru_hidden_size: int,
    num_heads: int,
    dropout: float,
):
    """Build the GRU + Temporal MHA + Residual/LN + AttentionPooling1D block matching Model D."""
    rnn_seq = layers.GRU(
        units=int(gru_hidden_size),
        return_sequences=True,
        name="gru",
    )(seq_input)

    temp_key_dim = max(1, gru_hidden_size // num_heads)
    temp_attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=temp_key_dim,
        dropout=dropout,
        name="temporal_mha",
    )(rnn_seq, rnn_seq)
    temp_attn = layers.Dropout(dropout, name="temporal_mha_dropout")(temp_attn)
    temp_repr = layers.LayerNormalization(epsilon=1e-5, name="temporal_ln")(
        rnn_seq + temp_attn
    )

    return AttentionPooling1D(
        units=gru_hidden_size, name="temporal_attention_pool"
    )(temp_repr)


def build_hierarchical_transformer_gru_ablation(
    variant: str,
    window_size: int = 20,
    num_features: int = 5,
    num_classes: int = 6,
    d_model: int = 16,
    num_heads: int = 2,
    dim_feedforward: int = 32,
    dropout: float = 0.2,
    gru_hidden_size: int = 32,
    batch_size: int | None = None,
) -> keras.Model:
    """Build ablation variant A, B, or C of Hierarchical Transformer-GRU.

    Args:
        variant: Ablation variant ('A', 'B', or 'C').
        window_size: Number of CAN frames in sliding window (default 20).
        num_features: Number of engineered features (default 5).
        num_classes: Number of classification classes (default 6).
        d_model: Hidden dimension for nibble tokens / projection (default 16).
        num_heads: Number of attention heads (default 2).
        dim_feedforward: Hidden dimension of spatial Transformer FFN (default 32).
        dropout: Dropout rate (default 0.2).
        gru_hidden_size: Hidden units in GRU and AttentionPooling1D (default 32).
        batch_size: Optional fixed batch size.
    """
    normalized = normalize_variant(variant)
    model_name = ablation_model_name(normalized)

    if normalized == "A":
        tokens_input = keras.Input(
            shape=(window_size, 19),
            batch_size=batch_size,
            dtype=tf.int32,
            name="tokens_input",
        )
        frame_seq = _build_spatial_transformer(
            tokens_input,
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        summary = AttentionPooling1D(
            units=gru_hidden_size, name="temporal_attention_pool"
        )(frame_seq)
        outputs = layers.Dense(
            units=int(num_classes),
            activation="softmax",
            name="classification_head",
        )(summary)
        return keras.Model(inputs=tokens_input, outputs=outputs, name=model_name)

    if normalized == "B":
        tokens_input = keras.Input(
            shape=(window_size, 19),
            batch_size=batch_size,
            dtype=tf.int32,
            name="tokens_input",
        )
        frame_seq = _build_spatial_transformer(
            tokens_input,
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        proj_seq = layers.Dense(
            d_model, activation="tanh", name="proj_spatial"
        )(frame_seq)
        summary = _build_temporal_block(
            proj_seq,
            gru_hidden_size=gru_hidden_size,
            num_heads=num_heads,
            dropout=dropout,
        )
        outputs = layers.Dense(
            units=int(num_classes),
            activation="softmax",
            name="classification_head",
        )(summary)
        return keras.Model(inputs=tokens_input, outputs=outputs, name=model_name)

    # normalized == "C"
    features_input = keras.Input(
        shape=(window_size, num_features),
        batch_size=batch_size,
        dtype=tf.float32,
        name="features_input",
    )
    proj_seq = layers.Dense(
        d_model, activation="tanh", name="proj_features"
    )(features_input)
    summary = _build_temporal_block(
        proj_seq,
        gru_hidden_size=gru_hidden_size,
        num_heads=num_heads,
        dropout=dropout,
    )
    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="classification_head",
    )(summary)
    return keras.Model(inputs=features_input, outputs=outputs, name=model_name)


__all__ = [
    "AttentionPooling1D",
    "CLSToken",
    "ExtractCLS",
    "NibbleFrameTokenizer",
    "VALID_VARIANTS",
    "ablation_input_key",
    "ablation_model_name",
    "build_hierarchical_transformer_gru_ablation",
    "normalize_variant",
    "parameter_counts",
]
