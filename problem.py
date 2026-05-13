"""
TRANSFORMER BLOCK FROM SCRATCH

Implement a GPT-style (decoder-only, causal) transformer block in PyTorch.
This is the core unit that gets stacked N times to build an LLM.

Run tests: python -m pytest tests.py -v
Per level: python -m pytest tests.py -v -k "TestLevel1"

Each level is small and testable. Implement them in order.
Target times are in the README. Talk out loud as you code if you're
practicing for interviews.

=== LEVEL 1: Scaled Dot-Product Attention ===
Implement: scaled_dot_product_attention(Q, K, V, mask=None) -> output, attn_weights
  attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Inputs:
  Q, K, V: (..., seq, d_k)  -- trailing dims matter; leading dims are batch/heads
  mask:    (seq, seq) bool, True = masked out (set to -inf before softmax)
Returns:
  output:       (..., seq, d_k)
  attn_weights: (..., seq, seq)

=== LEVEL 2: Multi-Head Attention ===
Implement a MultiHeadAttention module:
  - Project x into Q, K, V via three linear layers (d_model -> d_model)
  - Split each into num_heads, run scaled dot-product attention per head
  - Concatenate heads, apply output projection

Interface:
  forward(x, mask=None) -> output
  x:      (batch, seq, d_model)
  output: (batch, seq, d_model)

=== LEVEL 3: Feedforward Network ===
Implement a position-wise FFN:
  FFN(x) = Linear(GELU(Linear(x)))
  - First linear: d_model -> 4 * d_model
  - GELU activation
  - Second linear: 4 * d_model -> d_model

=== LEVEL 4: Transformer Block ===
Combine the pieces with pre-norm residual connections:
  x = x + MultiHeadAttention(LayerNorm(x), mask)
  x = x + FFN(LayerNorm(x))

This is the "pre-norm" variant used in modern LLMs (GPT-2+, Llama, Gemini).
Use TWO separate nn.LayerNorm modules — one per sublayer.

=== LEVEL 5: Causal Mask ===
Implement causal_mask(seq_len) -> bool Tensor of shape (seq_len, seq_len)
  - Upper triangular (excluding diagonal) should be True (masked out)
  - Lower triangular + diagonal should be False (visible)

Example for seq_len=4:
  [[F, T, T, T],
   [F, F, T, T],
   [F, F, F, T],
   [F, F, F, F]]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# LEVEL 1: Scaled Dot-Product Attention
# ============================================================

def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Q, K, V: (..., seq, d_k)    -- leading dims are broadcast (batch, optionally heads)
    mask:    (seq, seq) bool    -- True = mask this position out

    Returns:
      output:       (..., seq, d_k)
      attn_weights: (..., seq, seq)

    Hints:
      - Use @ or torch.matmul for batched matrix multiply.
      - d_k = Q.size(-1)
      - For masking: scores.masked_fill(mask, float('-inf'))
      - Mask BEFORE softmax, not after.
    """
    raise NotImplementedError


# ============================================================
# LEVEL 2: Multi-Head Attention
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention module.

    Implementation sketch:
      1. Three Linear layers: W_q, W_k, W_v (each d_model -> d_model)
      2. One output projection: W_o (d_model -> d_model)
      3. Reshape Q, K, V from (B, S, d_model) to (B, num_heads, S, d_k)
         where d_k = d_model / num_heads
      4. Call scaled_dot_product_attention (broadcasts over head dim)
      5. Reshape back to (B, S, d_model)
      6. Apply W_o

    Reshape pattern:
      view: (B, S, d_model) -> (B, S, num_heads, d_k)
      transpose(1, 2):       -> (B, num_heads, S, d_k)
    To undo:
      transpose(1, 2):       -> (B, S, num_heads, d_k)
      contiguous().view:     -> (B, S, d_model)

    .contiguous() is needed before .view() because .transpose() returns
    a non-contiguous view.
    """
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        # TODO:
        # - store d_model, num_heads, d_k
        # - define W_q, W_k, W_v, W_o as nn.Linear(d_model, d_model)
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:      (batch, seq, d_model)
        mask:   (seq, seq) bool, optional
        Returns: (batch, seq, d_model)
        """
        # TODO: implement the 6-step flow above
        raise NotImplementedError


# ============================================================
# LEVEL 3: Feedforward Network
# ============================================================

class FeedForward(nn.Module):
    """
    Position-wise feedforward network (per-token 2-layer MLP).
        FFN(x) = Linear(GELU(Linear(x)))
    """
    def __init__(self, d_model: int, d_ff: int = None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        # TODO: define two nn.Linear layers
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq, d_model) -> (batch, seq, d_model)"""
        raise NotImplementedError


# ============================================================
# LEVEL 4: Transformer Block (pre-norm)
# ============================================================

class TransformerBlock(nn.Module):
    """
    Pre-norm transformer block (GPT-2/Llama/Gemini style):

        x = x + MultiHeadAttention(LayerNorm(x), mask)
        x = x + FeedForward(LayerNorm(x))

    Note: you need TWO separate nn.LayerNorm modules.
    Each has its own learned scale/shift parameters.
    """
    def __init__(self, d_model: int, num_heads: int, d_ff: int = None):
        super().__init__()
        # TODO:
        # - ln1 = nn.LayerNorm(d_model)
        # - attn = MultiHeadAttention(d_model, num_heads)
        # - ln2 = nn.LayerNorm(d_model)
        # - ffn = FeedForward(d_model, d_ff)
        raise NotImplementedError

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """x: (batch, seq, d_model) -> (batch, seq, d_model)"""
        # TODO: attention sublayer with residual, then FFN sublayer with residual
        raise NotImplementedError


# ============================================================
# LEVEL 5: Causal Mask
# ============================================================

def causal_mask(seq_len: int) -> torch.Tensor:
    """
    Returns a (seq_len, seq_len) bool tensor where:
      - mask[i, j] = True if j > i  (future position, masked out)
      - mask[i, j] = False if j <= i (current or past, visible)

    Example for seq_len=4:
      [[F, T, T, T],
       [F, F, T, T],
       [F, F, F, T],
       [F, F, F, F]]

    Hint: torch.triu(torch.ones(n, n), diagonal=1).bool()
    """
    raise NotImplementedError
