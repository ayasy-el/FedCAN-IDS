"""TensorFlow/Keras implementation of Spatio-Temporal Transformer-GRU (st_transformer_gru).

2-level architecture:
1. Frame Nibbles Input: [B, W, 19] (int32) - 3 CAN ID nibbles + 16 payload nibbles.
2. Temporal Features Input: [B, W, N_feat] (float32) - engineered CAN temporal features.
3. Intra-Frame Spatial Transformer Submodule (TimeDistributed):
   - NibbleFrameTokenizer (Embedding(16, d_model) + [CLS] + PosEmbed(20, d_model))
   - MultiHeadAttention + Dropout + LayerNorm + FFN + Dropout + LayerNorm
   - ExtractCLS -> [B, W, d_model]
4. Gated Multimodal Feature Fusion:
   - GatedFusion(output_dim=d_model)([frame_seq, features_input]) -> [B, W, d_model]
5. Recurrent Temporal Modeling:
   - GRU(gru_hidden_size, return_sequences=False) -> [B, gru_hidden_size]
6. Classification Head:
   - Dense(num_classes, activation='softmax') -> [B, num_classes]
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model.hierarchical_transformer_gru import (
    CLSToken,
    ExtractCLS,
    GatedFusion,
    NibbleFrameTokenizer,
    parameter_counts,
)


def build_st_transformer_gru(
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
    """Build Spatio-Temporal Transformer-GRU model (final GRU state only)."""
    tokens_input = keras.Input(
        shape=(window_size, 19),
        batch_size=batch_size,
        dtype=tf.int32,
        name="tokens_input",
    )
    features_input = keras.Input(
        shape=(window_size, num_features),
        batch_size=batch_size,
        dtype=tf.float32,
        name="features_input",
    )

    # 1. Intra-Frame Spatial Transformer Submodule (per frame)
    frame_in = keras.Input(shape=(19,), dtype=tf.int32, name="frame_input")

    x = NibbleFrameTokenizer(
        d_model=d_model,
        name="nibble_tokenizer",
    )(frame_in)  # [B, 20, d_model]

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

    frame_summary = ExtractCLS(name="extract_cls")(x)  # [B, d_model]

    frame_module = keras.Model(
        inputs=frame_in,
        outputs=frame_summary,
        name="frame_transformer_submodule",
    )

    frame_seq = layers.TimeDistributed(
        frame_module, name="spatial_transformer"
    )(tokens_input)

    # 2. Gated Multimodal Feature Fusion
    fused_seq = GatedFusion(
        output_dim=d_model, name="gated_fusion"
    )([frame_seq, features_input])

    # 3. Recurrent Temporal Modeling (final GRU state only)
    temporal_summary = layers.GRU(
        units=int(gru_hidden_size),
        return_sequences=False,
        name="gru",
    )(fused_seq)  # [B, gru_hidden_size]

    # 4. Classification Head
    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="classification_head",
    )(temporal_summary)

    return keras.Model(
        inputs=[tokens_input, features_input],
        outputs=outputs,
        name="st_transformer_gru",
    )


__all__ = [
    "CLSToken",
    "ExtractCLS",
    "GatedFusion",
    "NibbleFrameTokenizer",
    "build_st_transformer_gru",
    "parameter_counts",
]
