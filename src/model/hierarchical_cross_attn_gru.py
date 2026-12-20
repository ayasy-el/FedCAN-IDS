"""TensorFlow/Keras implementation of Hierarchical Cross-Attention Transformer-GRU.

Replaces the intra-frame O(19x19) / O(20x20) self-attention + pooling with
1-Query Cross-Attention (1x19): a single learnable query token directly attends
to the 19 embedded CAN nibble tokens per frame (operating directly over
[B, W, 19] with attention_axes=(2,), without TimeDistributed or nested submodels).

Architecture Pipeline:
1. Frame Nibbles Input: [B, W, 19] (int32) - 19 nibbles per frame in range [0..15]:
   - nibbles 0..2: 3 CAN Arbitration ID nibbles (12 bits)
   - nibbles 3..18: 16 payload nibbles (upper & lower 4 bits for Data_0..Data_7)
2. Temporal Features Input: [B, W, N_feat] (float32) - 5 engineered CAN temporal features
3. Intra-Frame 1-Query Cross-Attention (direct 4D tensor ops, no TimeDistributed):
   - Shared Nibble Lookup Table: Embedding(16, d_model) + PosEmbed(19, d_model) -> [B, W, 19, d_model]
   - Learnable Query Token: [B, W, 1, d_model]
   - Cross-Attention (attention_axes=(2,)) -> 1x19 attention -> [B, W, 1, d_model]
   - Residual + LayerNorm + FFN (on 1 query token) + LayerNorm -> Reshape [B, W, d_model]
4. Gated Multimodal Feature Fusion:
   - Dynamic gating between spatial frame summary and temporal features -> [B, W, d_model]
5. Recurrent Temporal Modeling:
   - GRU(gru_hidden_size, return_sequences=True) -> [B, W, gru_hidden_size]
6. Inter-Frame Temporal Attention:
   - MultiHeadAttention across sliding window timesteps W -> [B, W, gru_hidden_size]
   - AttentionPooling1D across time dimension -> [B, gru_hidden_size]
7. Classification Head:
   - Dense(num_classes, activation='softmax') -> [B, num_classes]
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model.hierarchical_transformer_gru import (
    AttentionPooling1D,
    GatedFusion,
    parameter_counts,
)


@keras.utils.register_keras_serializable(package="hierarchical_cross_attn_gru")
class LearnableQueryToken(layers.Layer):
    """Generates a broadcastable single learnable query token [B, W, 1, d_model]."""

    def __init__(self, d_model: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)

    def build(self, input_shape):
        self.query_token = self.add_weight(
            name="query_token_weight",
            shape=(1, 1, 1, self.d_model),
            initializer="random_normal",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        window_size = tf.shape(inputs)[1]
        return tf.tile(self.query_token, [batch_size, window_size, 1, 1])

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], 1, self.d_model)

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config


@keras.utils.register_keras_serializable(package="hierarchical_cross_attn_gru")
class NibbleCrossAttnTokenizer(layers.Layer):
    """Embeds [B, W, 19] CAN frame nibbles with positional embeddings (no [CLS] token)."""

    def __init__(self, d_model: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.nibble_lookup = layers.Embedding(
            16, self.d_model, name="nibble_lookup_table"
        )
        self.pos_embed = layers.Embedding(19, self.d_model, name="pos_embed")

    def call(self, frame_tokens):
        # frame_tokens: [B, W, 19] (values 0..15)
        nibble_emb = self.nibble_lookup(frame_tokens)  # [B, W, 19, d_model]
        pos_idx = tf.range(19)
        pos = self.pos_embed(pos_idx)  # [19, d_model]
        return nibble_emb + pos

    def compute_output_shape(self, input_shape):
        return tuple(input_shape) + (self.d_model,)

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config


def build_hierarchical_cross_attn_gru(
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
    """Build Hierarchical 1-Query Cross-Attention Transformer-GRU model.

    Args:
        window_size: Number of CAN frames in sliding window (default 20).
        num_features: Number of temporal engineered features (default 5).
        num_classes: Number of classification classes (default 6).
        d_model: Hidden dimension for nibble tokens and frame representation (default 16).
        num_heads: Number of attention heads (default 2).
        dim_feedforward: Hidden dimension of FFN in frame block (default 32).
        dropout: Dropout rate (default 0.2).
        gru_hidden_size: Hidden units in temporal GRU layer (default 32).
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

    # -------------------------------------------------------------
    # 1. Intra-Frame 1-Query Cross-Attention (direct 4D, no TimeDistributed)
    # -------------------------------------------------------------
    kv_tokens = NibbleCrossAttnTokenizer(
        d_model=d_model,
        name="nibble_tokenizer",
    )(tokens_input)  # [B, W, 19, d_model]

    query = LearnableQueryToken(
        d_model=d_model,
        name="query_token",
    )(kv_tokens)  # [B, W, 1, d_model]

    key_dim = max(1, d_model // num_heads)
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout,
        attention_axes=(2,),
        name="spatial_cross_attn",
    )(query=query, value=kv_tokens, key=kv_tokens)  # [B, W, 1, d_model]
    attn_out = layers.Dropout(dropout, name="spatial_cross_attn_dropout")(attn_out)
    x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln1")(query + attn_out)

    # FFN runs only on the 1 compressed query token instead of all 19/20 tokens
    ffn = layers.Dense(dim_feedforward, activation="relu", name="spatial_ffn1")(x)
    ffn = layers.Dropout(dropout, name="spatial_ffn_dropout")(ffn)
    ffn = layers.Dense(d_model, name="spatial_ffn2")(ffn)
    x = layers.LayerNormalization(epsilon=1e-5, name="spatial_ln2")(x + ffn)

    frame_seq = layers.Reshape(
        (window_size, d_model), name="squeeze_query"
    )(x)  # [B, W, d_model]

    # -------------------------------------------------------------
    # 2. Gated Multimodal Feature Fusion
    # -------------------------------------------------------------
    fused_seq = GatedFusion(
        output_dim=d_model, name="gated_fusion"
    )([frame_seq, features_input])

    # -------------------------------------------------------------
    # 3. Recurrent Temporal Modeling (GRU with return_sequences=True)
    # -------------------------------------------------------------
    rnn_seq = layers.GRU(
        units=int(gru_hidden_size),
        return_sequences=True,
        name="gru",
    )(fused_seq)  # [B, W, gru_hidden_size]

    # -------------------------------------------------------------
    # 4. Inter-Frame Temporal Attention (Self-Attention across time)
    # -------------------------------------------------------------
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

    # Aggregate sequence across time W -> [B, gru_hidden_size]
    temporal_summary = AttentionPooling1D(
        units=gru_hidden_size, name="temporal_attention_pool"
    )(temp_repr)

    # -------------------------------------------------------------
    # 5. Classification Head
    # -------------------------------------------------------------
    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="classification_head",
    )(temporal_summary)

    return keras.Model(
        inputs=[tokens_input, features_input],
        outputs=outputs,
        name="hierarchical_cross_attn_gru",
    )


__all__ = [
    "AttentionPooling1D",
    "GatedFusion",
    "LearnableQueryToken",
    "NibbleCrossAttnTokenizer",
    "build_hierarchical_cross_attn_gru",
    "parameter_counts",
]
