"""
Tests for Transformer Block From Scratch.

Run all:     python -m pytest tests.py -v
Per level:   python -m pytest tests.py -v -k "TestLevel1"

Each class below tests one level. The tests both check correctness
and act as spec — read them if a description is ambiguous.

To run against the reference solution (to sanity-check the tests):
  change 'from reference_solution import' to 'from reference_solution import'.
"""

import math
import torch
import pytest

from problem import (
    scaled_dot_product_attention,
    MultiHeadAttention,
    FeedForward,
    TransformerBlock,
    causal_mask,
)


# Fix random seed so tests are reproducible.
torch.manual_seed(42)


# ============================================================
# LEVEL 1: Scaled Dot-Product Attention
# ============================================================

class TestLevel1Attention:
    def test_output_shape(self):
        B, S, D = 2, 4, 8
        Q = torch.randn(B, S, D)
        K = torch.randn(B, S, D)
        V = torch.randn(B, S, D)
        out, attn = scaled_dot_product_attention(Q, K, V)
        assert out.shape == (B, S, D)
        assert attn.shape == (B, S, S)

    def test_attention_sums_to_one(self):
        """Softmax output along last dim should sum to 1."""
        B, S, D = 2, 5, 8
        Q, K, V = torch.randn(B, S, D), torch.randn(B, S, D), torch.randn(B, S, D)
        _, attn = scaled_dot_product_attention(Q, K, V)
        sums = attn.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_scaling_factor(self):
        """
        If Q and K are identity-like, scaling by sqrt(d_k) should prevent
        softmax from saturating. Check that attention isn't one-hot.
        """
        d_k = 64
        B, S = 1, 4
        Q = torch.eye(S).unsqueeze(0).repeat(1, 1, d_k // S)
        K = Q.clone()
        V = torch.randn(B, S, d_k)
        _, attn = scaled_dot_product_attention(Q, K, V)
        max_vals = attn.max(dim=-1).values
        assert (max_vals < 0.99).all()

    def test_mask_applied(self):
        """Masked positions should have zero attention weight."""
        B, S, D = 1, 4, 8
        Q = torch.randn(B, S, D)
        K = torch.randn(B, S, D)
        V = torch.randn(B, S, D)

        mask = torch.zeros(S, S, dtype=torch.bool)
        mask[:, 2:] = True  # mask out positions 2 and 3

        _, attn = scaled_dot_product_attention(Q, K, V, mask=mask)
        assert torch.allclose(attn[0, :, 2:], torch.zeros(S, 2), atol=1e-5)

    def test_identical_qkv_gives_valid_output(self):
        """Self-attention (Q=K=V): output should be a valid weighted blend."""
        B, S, D = 1, 4, 8
        x = torch.randn(B, S, D)
        out, attn = scaled_dot_product_attention(x, x, x)
        assert out.shape == (B, S, D)
        diag = torch.diagonal(attn[0])
        assert diag.mean() > 0


# ============================================================
# LEVEL 2: Multi-Head Attention
# ============================================================

class TestLevel2MultiHeadAttention:
    def test_output_shape(self):
        B, S, D = 2, 6, 32
        mha = MultiHeadAttention(d_model=D, num_heads=4)
        x = torch.randn(B, S, D)
        out = mha(x)
        assert out.shape == (B, S, D)

    def test_parameter_count(self):
        """
        4 linear layers (W_q, W_k, W_v, W_o), each (d_model x d_model) + bias.
        Total params = 4 * (d_model^2 + d_model)
        """
        D = 16
        mha = MultiHeadAttention(d_model=D, num_heads=2)
        total = sum(p.numel() for p in mha.parameters())
        expected = 4 * (D * D + D)
        assert total == expected

    def test_different_heads(self):
        """Should work with different num_heads as long as d_model is divisible."""
        torch.manual_seed(0)
        D = 16
        x = torch.randn(1, 4, D)
        mha1 = MultiHeadAttention(d_model=D, num_heads=2)
        mha2 = MultiHeadAttention(d_model=D, num_heads=4)
        out1 = mha1(x)
        out2 = mha2(x)
        assert out1.shape == out2.shape == (1, 4, D)

    def test_gradient_flow(self):
        """Loss should backprop through all parameters."""
        mha = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 3, 8, requires_grad=True)
        out = mha(x)
        out.sum().backward()
        for p in mha.parameters():
            assert p.grad is not None


# ============================================================
# LEVEL 3: Feedforward Network
# ============================================================

class TestLevel3FFN:
    def test_output_shape(self):
        B, S, D = 2, 4, 16
        ffn = FeedForward(d_model=D)
        x = torch.randn(B, S, D)
        out = ffn(x)
        assert out.shape == (B, S, D)

    def test_expansion_ratio(self):
        """Default d_ff should be 4 * d_model."""
        D = 32
        ffn = FeedForward(d_model=D)
        total = sum(p.numel() for p in ffn.parameters())
        expected = 2 * D * (4 * D) + 4 * D + D
        assert total == expected

    def test_custom_d_ff(self):
        ffn = FeedForward(d_model=16, d_ff=24)
        x = torch.randn(1, 3, 16)
        out = ffn(x)
        assert out.shape == (1, 3, 16)

    def test_nonlinear(self):
        """FFN should be nonlinear (GELU breaks strict linearity)."""
        ffn = FeedForward(d_model=8)
        x = torch.randn(1, 3, 8)
        out_x = ffn(x)
        out_2x = ffn(2 * x)
        assert not torch.allclose(out_2x, 2 * out_x, atol=1e-3)


# ============================================================
# LEVEL 4: Transformer Block
# ============================================================

class TestLevel4TransformerBlock:
    def test_output_shape(self):
        B, S, D = 2, 8, 32
        block = TransformerBlock(d_model=D, num_heads=4)
        x = torch.randn(B, S, D)
        out = block(x)
        assert out.shape == (B, S, D)

    def test_residual_connections(self):
        """
        With residual connections, output magnitude should be comparable
        to input even at initialization.
        """
        D = 64
        block = TransformerBlock(d_model=D, num_heads=4)
        block.eval()
        x = torch.randn(1, 4, D) * 0.5
        out = block(x)
        assert out.shape == x.shape
        assert not torch.allclose(out, torch.zeros_like(out))

    def test_gradient_flow(self):
        block = TransformerBlock(d_model=16, num_heads=4)
        x = torch.randn(1, 4, 16, requires_grad=True)
        out = block(x)
        out.sum().backward()
        for p in block.parameters():
            assert p.grad is not None
        assert x.grad is not None

    def test_stacking(self):
        """Multiple blocks should compose cleanly."""
        D = 16
        blocks = torch.nn.ModuleList([
            TransformerBlock(d_model=D, num_heads=4) for _ in range(3)
        ])
        x = torch.randn(2, 5, D)
        for block in blocks:
            x = block(x)
        assert x.shape == (2, 5, D)


# ============================================================
# LEVEL 5: Causal Mask
# ============================================================

class TestLevel5CausalMask:
    def test_shape_and_dtype(self):
        mask = causal_mask(5)
        assert mask.shape == (5, 5)
        assert mask.dtype == torch.bool

    def test_upper_triangular_masked(self):
        """Positions j > i should be True (masked out)."""
        mask = causal_mask(4)
        expected = torch.tensor([
            [False, True,  True,  True],
            [False, False, True,  True],
            [False, False, False, True],
            [False, False, False, False],
        ])
        assert torch.equal(mask, expected)

    def test_causal_attention_integration(self):
        """
        With causal mask, position i should not attend to any position > i.

        Test: modify the last token drastically. Positions 0..S-2 should
        produce IDENTICAL output before and after, because they can't see
        the last position.
        """
        B, S, D = 1, 6, 16
        mha = MultiHeadAttention(d_model=D, num_heads=4)
        x = torch.randn(B, S, D)
        mask = causal_mask(S)

        x_modified = x.clone()
        x_modified[0, -1, :] += 100.0

        out1 = mha(x, mask=mask)
        out2 = mha(x_modified, mask=mask)

        assert torch.allclose(out1[0, :-1, :], out2[0, :-1, :], atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
