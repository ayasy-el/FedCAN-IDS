"""TensorFlow/Keras implementation of Hierarchical Dual 1-Query Cross-Attention Transformer.

GRU-free hierarchical architecture using Perceiver/Transformer-like 1-query
cross-attention encoder blocks (Cross-Attention + Dropout + Residual +
LayerNorm + FFN + Dropout + Residual + LayerNorm) at both the intra-frame
spatial level and the inter-frame temporal level.

Architecture Pipeline:
1. Frame Nibbles Input: [B, W, 19] (int32) - 3 CAN ID nibbles + 16 payload nibbles.
2. Temporal Features Input: [B, W, N_feat] (float32) - engineered CAN features.
3. Intra-Frame Spatial 1-Query Cross-Attention Block (direct 4D, no TimeDistributed):
   - NibbleCrossAttnTokenizer: Embedding(16, d_model) + PosEmbed(19, d_model)
     -> [B, W, 19, d_model]
   - LearnableQueryToken -> [B, W, 1, d_model]
   - MultiHeadAttention(attention_axes=(2,), dropout=dropout) -> [B, W, 1, d_model]
   - Dropout + LayerNorm (no residual to constant query token)
   - FFN: Dense(dim_feedforward, relu) -> Dropout -> Dense(d_model) + Residual + LayerNorm
   - Reshape -> [B, W, d_model]
4. Gated Multimodal Feature Fusion:
   - GatedFusion(output_dim=d_model)([frame_seq, features_input]) -> [B, W, d_model]
5. Inter-Frame Temporal 1-Query Cross-Attention Block (no GRU):
   - TemporalPositionalEmbedding(window_size, d_model) -> [B, W, d_model]
   - TemporalQueryToken -> [B, 1, d_model]
   - MultiHeadAttention(dropout=dropout) -> [B, 1, d_model]
   - Dropout + LayerNorm (no residual to constant query token)
   - FFN: Dense(dim_feedforward, relu) -> Dropout -> Dense(d_model) + Residual + LayerNorm
   - Reshape -> [B, d_model]
6. Classification Head:
   - Dense(num_classes, activation='softmax') -> [B, num_classes]
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model.hierarchical_cross_attn_gru import (
    LearnableQueryToken,
    NibbleCrossAttnTokenizer,
)
from model.hierarchical_dual_cross_attn import (
    TemporalPositionalEmbedding,
    TemporalQueryToken,
)
from model.hierarchical_transformer_gru import GatedFusion, parameter_counts


def build_hierarchical_dual_cross_attn_transformer(
    window_size: int = 20,
    num_features: int = 5,
    num_classes: int = 6,
    d_model: int = 16,
    num_heads: int = 2,
    dim_feedforward: int = 32,
    dropout: float = 0.1,
    batch_size: int | None = None,
) -> keras.Model:
    """Build Transformer-like Hierarchical Dual 1-Query Cross-Attention model (no GRU).

    Args:
        window_size: Number of CAN frames in sliding window.
        num_features: Number of temporal engineered features.
        num_classes: Number of classification classes.
        d_model: Hidden dimension for nibble tokens, fusion, and attention.
        num_heads: Number of attention heads for spatial and temporal cross-attention.
        dim_feedforward: Hidden dimension of FFN in both spatial and temporal blocks.
        dropout: Dropout rate used in attention, residual, and FFN layers.
        batch_size: Optional fixed batch size.
    """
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

    key_dim = max(1, d_model // num_heads)

    # 1. Intra-Frame Spatial 1-Query Cross-Attention Transformer Block
    spatial_kv = NibbleCrossAttnTokenizer(
        d_model=d_model,
        name="nibble_tokenizer",
    )(tokens_input)  # [B, W, 19, d_model]

    spatial_query = LearnableQueryToken(
        d_model=d_model,
        name="spatial_query_token",
    )(spatial_kv)  # [B, W, 1, d_model]

    spatial_attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        attention_axes=(2,),
        name="spatial_cross_attn",
    )(query=spatial_query, value=spatial_kv, key=spatial_kv)  # [B, W, 1, d_model]
    spatial_attn = layers.Dropout(dropout, name="spatial_cross_attn_dropout")(spatial_attn)
    # No residual to constant spatial_query: adding a sample-invariant vector
    # before LayerNorm drowns out the attention output during early training.
    spatial_x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln1")(
        spatial_attn
    )

    # FFN runs only on the 1 compressed spatial query token per frame
    spatial_ffn = layers.Dense(dim_feedforward, activation="relu", name="spatial_ffn1")(
        spatial_x
    )
    spatial_ffn = layers.Dropout(dropout, name="spatial_ffn_dropout")(spatial_ffn)
    spatial_ffn = layers.Dense(d_model, name="spatial_ffn2")(spatial_ffn)
    spatial_x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln2")(
        spatial_x + spatial_ffn
    )

    frame_seq = layers.Reshape(
        (window_size, d_model),
        name="squeeze_spatial_query",
    )(spatial_x)  # [B, W, d_model]

    # 2. Gated Multimodal Feature Fusion
    fused_seq = GatedFusion(
        output_dim=d_model,
        name="gated_fusion",
    )([frame_seq, features_input])  # [B, W, d_model]

    # 3. Inter-Frame Temporal 1-Query Cross-Attention Transformer Block (no GRU)
    temporal_kv = TemporalPositionalEmbedding(
        window_size=window_size,
        d_model=d_model,
        name="temporal_pos_embed",
    )(fused_seq)  # [B, W, d_model]

    temporal_query = TemporalQueryToken(
        d_model=d_model,
        name="temporal_query_token",
    )(temporal_kv)  # [B, 1, d_model]

    temporal_attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        name="temporal_cross_attn",
    )(query=temporal_query, value=temporal_kv, key=temporal_kv)  # [B, 1, d_model]
    temporal_attn = layers.Dropout(dropout, name="temporal_cross_attn_dropout")(
        temporal_attn
    )
    # No residual to constant temporal_query: keep LayerNorm purely on the
    # input-dependent attention output while retaining the FFN residual below.
    temporal_x = layers.LayerNormalization(epsilon=1e-5, name="temporal_ln1")(
        temporal_attn
    )

    # FFN runs only on the 1 compressed temporal query token per window
    temporal_ffn = layers.Dense(
        dim_feedforward, activation="relu", name="temporal_ffn1"
    )(temporal_x)
    temporal_ffn = layers.Dropout(dropout, name="temporal_ffn_dropout")(temporal_ffn)
    temporal_ffn = layers.Dense(d_model, name="temporal_ffn2")(temporal_ffn)
    temporal_x = layers.LayerNormalization(epsilon=1e-5, name="temporal_ln2")(
        temporal_x + temporal_ffn
    )

    temporal_summary = layers.Reshape(
        (d_model,),
        name="squeeze_temporal_query",
    )(temporal_x)  # [B, d_model]

    # 4. Classification Head
    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="classification_head",
    )(temporal_summary)  # [B, num_classes]

    return keras.Model(
        inputs=[tokens_input, features_input],
        outputs=outputs,
        name="hierarchical_dual_cross_attn_transformer",
    )


__all__ = [
    "GatedFusion",
    "LearnableQueryToken",
    "NibbleCrossAttnTokenizer",
    "TemporalPositionalEmbedding",
    "TemporalQueryToken",
    "build_hierarchical_dual_cross_attn_transformer",
    "parameter_counts",
]
