"""
REFERENCE SOLUTION — Transformer Block From Scratch

DO NOT READ THIS UNTIL YOU'VE ATTEMPTED EACH LEVEL YOURSELF.

This is the full implementation. It's short on purpose — the whole point
of this exercise is to see how little code it takes, once the concepts
are clear.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# LEVEL 1: Scaled Dot-Product Attention
# ============================================================

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Works for both (B, S, d_k) and (B, num_heads, S, d_k) because
    the leading dims are broadcast through matmul.
    """
    d_k = Q.size(-1)
    # (..., S, d_k) @ (..., d_k, S) -> (..., S, S)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        # mask shape (S, S) broadcasts over any leading dims.
        # Set masked positions to -inf so softmax sends them to 0.
        scores = scores.masked_fill(mask, float('-inf'))

    attn = F.softmax(scores, dim=-1)
    out = attn @ V
    return out, attn


# ============================================================
# LEVEL 2: Multi-Head Attention
# ============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # One big projection per role; reshape into heads later.
        # This is mathematically equivalent to num_heads separate
        # (d_model, d_k) projections but much faster on GPUs.
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, S, D = x.shape

        # Project, then split into heads.
        # After view + transpose: (B, num_heads, S, d_k)
        Q = self.W_q(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, S, self.num_heads, self.d_k).transpose(1, 2)

        # Attention broadcasts over the heads dim.
        out, _ = scaled_dot_product_attention(Q, K, V, mask=mask)

        # Concatenate heads: undo the transpose + view.
        # .contiguous() is required because .transpose() returns a non-contiguous view.
        out = out.transpose(1, 2).contiguous().view(B, S, D)

        return self.W_o(out)


# ============================================================
# LEVEL 3: Feedforward Network
# ============================================================

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


# ============================================================
# LEVEL 4: Transformer Block (pre-norm)
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None):
        super().__init__()
        # Two LayerNorms — one per sublayer. Each has its own learned
        # scale/shift parameters.
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x, mask=None):
        # Pre-norm: x = x + sublayer(LayerNorm(x))
        # (Contrast with post-norm: x = LayerNorm(x + sublayer(x)))
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ffn(self.ln2(x))
        return x


# ============================================================
# LEVEL 5: Causal Mask
# ============================================================

def causal_mask(seq_len):
    """
    Upper-triangular (excluding diagonal) is True = masked out.
    Lower-triangular + diagonal is False = visible.

    Position i can attend to positions 0..i.
    """
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
