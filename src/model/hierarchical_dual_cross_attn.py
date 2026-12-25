"""TensorFlow/Keras implementation of Hierarchical Dual 1-Query Cross-Attention.

Minimal GRU-free hierarchical architecture with no dropout, LayerNorm, FFN, or
residual layers:
1. Frame Nibbles Input: [B, W, 19] (int32) - 3 CAN ID nibbles + 16 payload nibbles.
2. Temporal Features Input: [B, W, N_feat] (float32) - engineered CAN features.
3. Intra-Frame Spatial 1-Query Cross-Attention (direct 4D, no TimeDistributed):
   - NibbleCrossAttnTokenizer: Embedding(16, d_model) + PosEmbed(19, d_model)
     -> [B, W, 19, d_model]
   - LearnableQueryToken -> [B, W, 1, d_model]
   - MultiHeadAttention(attention_axes=(2,), dropout=0.0) -> [B, W, 1, d_model]
   - Reshape -> [B, W, d_model]
4. Gated Multimodal Feature Fusion:
   - GatedFusion(output_dim=d_model)([frame_seq, features_input]) -> [B, W, d_model]
5. Inter-Frame Temporal 1-Query Cross-Attention (no GRU):
   - TemporalPositionalEmbedding(window_size, d_model) -> [B, W, d_model]
   - TemporalQueryToken -> [B, 1, d_model]
   - MultiHeadAttention(dropout=0.0) -> [B, 1, d_model]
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
from model.hierarchical_transformer_gru import GatedFusion, parameter_counts


@keras.utils.register_keras_serializable(package="hierarchical_dual_cross_attn")
class TemporalPositionalEmbedding(layers.Layer):
    """Adds learnable positional embeddings across the window dimension [B, W, d_model]."""

    def __init__(self, window_size: int = 20, d_model: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.window_size = int(window_size)
        self.d_model = int(d_model)
        self.pos_embed = layers.Embedding(
            self.window_size, self.d_model, name="pos_embed"
        )

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        pos_idx = tf.range(seq_len)
        pos = self.pos_embed(pos_idx)
        return inputs + pos

    def compute_output_shape(self, input_shape):
        return tuple(input_shape)

    def get_config(self):
        config = super().get_config()
        config.update({"window_size": self.window_size, "d_model": self.d_model})
        return config


@keras.utils.register_keras_serializable(package="hierarchical_dual_cross_attn")
class TemporalQueryToken(layers.Layer):
    """Generates a broadcastable single learnable temporal query token [B, 1, d_model]."""

    def __init__(self, d_model: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)

    def build(self, input_shape):
        self.query_token = self.add_weight(
            name="query_token_weight",
            shape=(1, 1, self.d_model),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        return tf.tile(self.query_token, [batch_size, 1, 1])

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1, self.d_model)

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config


def build_hierarchical_dual_cross_attn(
    window_size: int = 20,
    num_features: int = 5,
    num_classes: int = 6,
    d_model: int = 16,
    num_heads: int = 2,
    batch_size: int | None = None,
) -> keras.Model:
    """Build minimal Hierarchical Dual 1-Query Cross-Attention model (no GRU).

    Args:
        window_size: Number of CAN frames in sliding window.
        num_features: Number of temporal engineered features.
        num_classes: Number of classification classes.
        d_model: Hidden dimension for nibble tokens, fusion, and attention.
        num_heads: Number of attention heads for spatial and temporal cross-attention.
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

    # 1. Intra-Frame Spatial 1-Query Cross-Attention (direct 4D, no TimeDistributed)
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
        dropout=0.0,
        attention_axes=(2,),
        name="spatial_cross_attn",
    )(query=spatial_query, value=spatial_kv, key=spatial_kv)  # [B, W, 1, d_model]

    frame_seq = layers.Reshape(
        (window_size, d_model),
        name="squeeze_spatial_query",
    )(spatial_attn)  # [B, W, d_model]

    # 2. Gated Multimodal Feature Fusion
    fused_seq = GatedFusion(
        output_dim=d_model,
        name="gated_fusion",
    )([frame_seq, features_input])  # [B, W, d_model]

    # 3. Inter-Frame Temporal 1-Query Cross-Attention (no GRU)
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
        dropout=0.0,
        name="temporal_cross_attn",
    )(query=temporal_query, value=temporal_kv, key=temporal_kv)  # [B, 1, d_model]

    temporal_summary = layers.Reshape(
        (d_model,),
        name="squeeze_temporal_query",
    )(temporal_attn)  # [B, d_model]

    # 4. Direct Classification Head
    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="classification_head",
    )(temporal_summary)  # [B, num_classes]

    return keras.Model(
        inputs=[tokens_input, features_input],
        outputs=outputs,
        name="hierarchical_dual_cross_attn",
    )


__all__ = [
    "GatedFusion",
    "LearnableQueryToken",
    "NibbleCrossAttnTokenizer",
    "TemporalPositionalEmbedding",
    "TemporalQueryToken",
    "build_hierarchical_dual_cross_attn",
    "parameter_counts",
]
