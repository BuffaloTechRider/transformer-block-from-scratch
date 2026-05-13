# Levels 3 & 4: FFN and the Transformer Block

## The Feed-Forward Network

Per-position, per-token 2-layer MLP:

```
FFN(x) = Linear(GELU(Linear(x)))
  - First linear:  d_model -> 4 * d_model    (expand)
  - GELU activation
  - Second linear: 4 * d_model -> d_model    (project back)
```

Applied independently to each token. No cross-token mixing (that's attention's job).

### Why the 4× Expansion

Empirical sweet spot. The FFN needs to be bigger than `d_model` to have room to do useful nonlinear transformations, but scaling beyond 4× gives diminishing returns. The 2017 transformer paper settled on 4× and essentially nobody has moved off it.

Modern variants like SwiGLU use `(8/3) × d_model` to compensate for having an extra multiplicative path. But "4× expansion" is the default you'll see in almost any transformer.

### Why GELU Instead of ReLU

Smoother gradient. ReLU's hard zero at `x=0` creates "dead" neurons and gradient discontinuities. GELU's curve is smoother, which gives cleaner gradients and slightly better training dynamics.

In practice, the difference is small for any one model, but GELU has become the default in large language models.

### Why It's Called "Position-Wise"

The same MLP weights are applied to every position in the sequence. There's no cross-position mixing here. Each token's representation gets transformed independently.

This is a feature, not a bug. Attention already mixed information across positions. The FFN's job is to **process** what attention delivered. Separation of concerns:

- Attention → mix information between tokens
- FFN → transform each token's information

### Where Knowledge Lives

The FFN is where most of the model's parameters live (typically ~2/3 of the total). It's also where most of the model's **factual knowledge** is stored, based on interpretability research.

When you fine-tune an LLM, it's mostly the FFN weights that change. Attention patterns are more stable; factual associations live in the MLP.

## The Transformer Block

Assemble the pieces:

```python
def forward(self, x, mask=None):
    x = x + self.attn(self.ln1(x), mask=mask)   # attention sublayer
    x = x + self.ffn(self.ln2(x))                # FFN sublayer
    return x
```

Two sublayers, each wrapped in **LayerNorm + residual**. That's the whole block.

### Pre-Norm vs. Post-Norm

The 2017 original transformer used **post-norm**:

```
x = LayerNorm(x + sublayer(x))
```

LayerNorm applied **after** the residual addition.

Modern models (GPT-2+, Llama, Gemini) use **pre-norm**:

```
x = x + sublayer(LayerNorm(x))
```

LayerNorm applied **before** the sublayer, inside the residual.

### Why Modern Switched

Post-norm is unstable for very deep models (50+ layers). Gradients have to flow through a normalization at every layer, which can rescale them in ways that disrupt training.

Pre-norm keeps a clean residual "highway" through the entire network. Gradients flow directly from output to input through the residual connections, unaffected by normalization. This is what makes 80+ layer models trainable.

GPT-2 (2019) was the first major model to switch to pre-norm. Virtually everyone followed.

### Why You Need Two LayerNorms (Not One)

```python
self.ln1 = nn.LayerNorm(d_model)   # for the attention sublayer
self.ln2 = nn.LayerNorm(d_model)   # for the FFN sublayer
```

Each LayerNorm has its own learned scale (`gamma`) and shift (`beta`) parameters. Sharing one LayerNorm between sublayers would force attention and FFN inputs to be normalized the same way, which empirically hurts.

Common bug: using `F.layer_norm(x)` (the functional form). That has **no learned parameters** and requires you to pass `normalized_shape` explicitly. Use the module form `nn.LayerNorm(d_model)`, instantiated twice.

## Residual Connections

The `+` in `x = x + sublayer(x)` is critical. Two reasons:

### 1. Gradient Flow

Without residuals, gradients shrink exponentially as they flow backward through many layers (vanishing gradient problem). With residuals, gradients have a "highway" that bypasses each sublayer, keeping them strong at any depth.

This was the breakthrough from ResNet (2015) that made really deep networks (100+ layers) trainable.

### 2. Learning Deltas, Not Replacements

Each sublayer learns to produce a small additive correction to the running representation, rather than replacing it entirely.

If a sublayer is useless, it can just output ~0 and leave `x` unchanged. The identity function is trivially learnable as the initialization baseline.

Without residuals, every sublayer has to produce a full-quality output from scratch. Much harder.

## Common Bugs in the Block

1. **Sharing one LayerNorm between sublayers.** Use two.
2. **Using `F.layer_norm` instead of `nn.LayerNorm`.** The functional form has no learned parameters.
3. **Putting LayerNorm after the residual (post-norm) without knowing.** Works but is subtly worse at depth. Pre-norm is standard.
4. **Forgetting the residual.** Without `x + ...`, you lose gradient flow and the model won't train.
5. **Writing `x = x + sublayer(x)` instead of `x = x + sublayer(LayerNorm(x))`.** You need the LayerNorm inside the sublayer call, not on the residual.

## Why This Is "A Transformer Block"

Everything we've built here — pre-norm, two sublayers, residuals, LayerNorm, multi-head attention, MLP with GELU — is the GPT-2 style decoder-only transformer block. This is the unit that gets stacked N times (typically 12-96) to make a full LLM.

What's missing to make a full LLM:
- Token embedding layer (input side)
- Positional embedding or RoPE (add position info)
- N transformer blocks (this repo implements one)
- Final LayerNorm
- Language model head (output projection to vocab)

That's it. Everything else is optimization and scale.
