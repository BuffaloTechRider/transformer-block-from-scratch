# Level 2: Multi-Head Attention

## Why Multiple Heads

One attention operation learns one kind of "routing pattern" between positions. Multi-head attention runs `num_heads` attention operations in parallel, each with its own learned projections.

Different heads specialize:
- One might track syntactic dependencies (verb → subject)
- Another might track coreference (pronoun → antecedent)
- Another might track entity mentions across the sequence

This is distributed specialization. One monolithic attention head is much less expressive than many parallel specialists.

## The Standard Design

```
d_model    = 512 (for example)
num_heads  = 8
d_k        = d_model / num_heads = 64   (per-head dimension)
```

Each head operates on a `d_k`-dim slice of the `d_model` vector.

## The Implementation Trick

The naive implementation has `num_heads` separate sets of three small projections:

```python
# Naive: slow on GPU
for head in range(num_heads):
    q_h = W_q[head](x)   # (d_model, d_k)
    k_h = W_k[head](x)
    v_h = W_v[head](x)
    out_h = attention(q_h, k_h, v_h)
```

Instead, use one big `(d_model, d_model)` projection per role and reshape afterward:

```python
# Fast
Q = self.W_q(x)                                    # (B, S, d_model)
Q = Q.view(B, S, num_heads, d_k).transpose(1, 2)   # (B, num_heads, S, d_k)
# Same for K, V.
out, _ = scaled_dot_product_attention(Q, K, V, mask)
out = out.transpose(1, 2).contiguous().view(B, S, d_model)
out = self.W_o(out)                                 # (B, S, d_model)
```

Mathematically identical to the naive version (the big matrix is just the concatenation of `num_heads` smaller matrices). Much faster on GPU because one big GEMM beats many small ones.

## The Reshape Dance

This is the part that confuses people. Let's trace through the shapes:

```
Input x:        (B, S, d_model)
After W_q(x):   (B, S, d_model)

Split into heads:
  view(B, S, num_heads, d_k):     (B, S, num_heads, d_k)
  transpose(1, 2):                 (B, num_heads, S, d_k)

Now each "head" is (S, d_k), and we have num_heads of them per batch.

Attention runs on all heads in parallel (the heads dim is broadcast):
  out: (B, num_heads, S, d_k)

Concatenate back:
  transpose(1, 2):                 (B, S, num_heads, d_k)
  contiguous().view(B, S, d_model): (B, S, d_model)

Now the per-head outputs are concatenated along the last dim.
```

## Why `.contiguous()` Before `.view()`

`.transpose()` doesn't actually move data — it just changes the strides (how PyTorch reads the underlying memory). The data is still in the original order, but now axis 1 and axis 2 have "weird" strides.

`.view()` requires contiguous memory to work. If you call `.view()` on a transposed tensor, you get a `RuntimeError`.

`.contiguous()` makes a copy with standard memory layout. Then `.view()` works.

(Alternative: use `.reshape()` instead of `.view()`. `.reshape()` calls `.contiguous()` for you when needed. Minor performance difference; `.view()` is explicit about the intent.)

## Why W_o

After concatenating the head outputs, you apply one more linear layer `W_o` to mix information across heads. Without `W_o`, the heads produce independent outputs that get concatenated but never combined. With it, the model learns how to weight and mix the different heads' contributions.

Parameter count check: 4 linear layers (W_q, W_k, W_v, W_o), each `d_model × d_model`:

```
Total params = 4 × (d_model² + d_model)
            = 4 × d_model × (d_model + 1)   # +1 for bias
```

For `d_model = 16`: `4 × 16 × 17 = 1088` params. The test checks exactly this.

## Common Bugs

1. **Not assigning reshape results.** `Q.view(...).transpose(...)` returns a new tensor; you must assign `Q = Q.view(...).transpose(...)`. Without assignment, Q stays unreshaped.
2. **Forgetting `.contiguous()`.** `.view()` after `.transpose()` raises a RuntimeError.
3. **Using the wrong head/seq dimension order.** Attention expects `(..., S, d_k)` at the trailing dims. If you don't transpose, attention sees heads as the sequence dimension and produces nonsense.
4. **Calling `.forward()` directly.** Use `self.attn(x)`, not `self.attn.forward(x)`. The former invokes `nn.Module.__call__` which sets up autograd state and hooks.

## A Subtle Test

One of the tests checks that modifying the last token with a causal mask leaves earlier positions' output *identical*. This is a great integration test because:

- If multi-head reshape is wrong, heads might attend across each other's positions and you'd see contamination.
- If the mask isn't threaded through to `scaled_dot_product_attention`, the last token leaks into earlier positions.
- If the mask is applied incorrectly, you'd see numerical drift.

Any of these bugs fail that one test cleanly, which is why it's worth implementing.
