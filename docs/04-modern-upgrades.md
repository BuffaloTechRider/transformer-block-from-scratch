# What Frontier Models Do Differently

The block you built is the 2019 GPT-2 architecture. It's still ~95% of what frontier models (Llama 3, Gemini, Claude) ship today. The last 5% is six specific upgrades, each solving a concrete problem.

This doc is a map from what you built to the modern version. Each upgrade is optional to implement — they're refinements, not fundamentals.

## Upgrade 1: RMSNorm Replaces LayerNorm

**Your version:** `nn.LayerNorm` subtracts the mean and divides by the standard deviation, then applies learned scale and shift.

**Modern version:** `RMSNorm` skips the mean subtraction:

```python
def rmsnorm(x, weight, eps=1e-6):
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
    return x / (rms + eps) * weight
```

**Why:** Empirically the mean-subtraction in LayerNorm doesn't help much for LLMs, and RMSNorm is faster (fewer operations). Used by Llama, Mistral, Gemma. LayerNorm is still fine; RMSNorm is a small speed win.

## Upgrade 2: Grouped-Query Attention (GQA)

**Your version:** Multi-head attention has `num_heads` separate Q, K, V projections — e.g., 32 of each.

**Problem:** At inference, the KV-cache grows linearly with `num_heads × seq_len`. For a 70B model with 64 heads and 8K context, that's gigabytes of memory.

**Modern version:** Share K and V across groups of Q heads:

```
Standard MHA:  num_heads Q, num_heads K, num_heads V       (e.g., 32, 32, 32)
Grouped-Query: num_heads Q, num_kv_groups K, num_kv_groups V (e.g., 32, 8, 8)
```

Q heads within the same group share the same K and V. This cuts KV-cache memory by 4-8× with minimal quality loss.

Used by Llama 2+, Llama 3, Mistral, Gemini, most modern models. Llama 3 70B: 64 Q heads, 8 KV heads = 8× smaller KV-cache.

## Upgrade 3: Rotary Positional Embedding (RoPE)

**Your version:** Probably implicit — no explicit positional encoding needed for a single block test. A full LLM adds absolute position embeddings (sinusoidal or learned) to the input.

**Problem:** Absolute position embeddings don't extrapolate well to sequences longer than training.

**Modern version:** RoPE rotates Q and K vectors by an angle proportional to their position, **inside** the attention computation:

```python
# Pseudocode
def apply_rope(q, k, positions):
    # Split q, k into pairs of dimensions
    # Rotate each pair by angle = position * freq
    # Different dim pairs get different frequencies
    return rotated_q, rotated_k
```

Why it's clever:
- Position info lives in Q and K, not in the input embedding
- The dot product `Q_i · K_j` only depends on `(i - j)` — **relative** position, not absolute
- Extrapolates better to longer contexts than what was trained on

Used by Llama, Mistral, Gemini, GPT-NeoX. Virtually universal now.

## Upgrade 4: SwiGLU FFN Replaces GELU MLP

**Your version:**
```
FFN(x) = Linear2(GELU(Linear1(x)))
```
Two linear layers with GELU in between.

**Modern version (SwiGLU):**
```
FFN(x) = Linear_down(Swish(Linear_gate(x)) * Linear_up(x))
```

Three linear layers. The "gate" path gets a Swish (aka SiLU) activation, the "up" path is linear, and they're **multiplied elementwise** before the down-projection.

```python
def swiglu(x, gate_w, up_w, down_w):
    return down_w @ (F.silu(gate_w @ x) * (up_w @ x))
```

**Why it helps:** The gate multiplication adds dynamic routing — the FFN can "turn off" channels based on input, which is more expressive than a fixed nonlinearity.

**Cost:** 50% more parameters in the FFN. To keep total params constant, shrink `d_ff` from `4 * d_model` to `(8/3) * d_model`.

Used by Llama, PaLM, Gemini.

## Upgrade 5 (Optional): Mixture of Experts (MoE)

**Your version:** One FFN per layer. Every token goes through it.

**Problem:** To get more capability, you want more parameters. But more parameters = slower inference (every token touches every parameter).

**Modern version:** Replace the single FFN with N "experts," and a small router decides which experts each token uses (typically top-2 of 8):

```
Dense FFN:  1 FFN with d_ff params, every token goes through
MoE FFN:    8 FFNs (experts), each token goes through top-2
            Total params: 8x larger
            Active params per token: 25% of total
```

A small router network picks which experts each token uses. Training is complex (load balancing, preventing expert collapse), but the result is more quality per inference FLOP.

Used by Mixtral 8x7B, Gemini Ultra, DeepSeek-V2, GPT-4 (reportedly).

Not every frontier model uses MoE — Llama 3 is still dense. But it's common for very large models.

## Upgrade 6 (Optional): Sliding Window / Attention Variants

**Your version:** Full self-attention. Cost is O(seq_len²).

**Problem:** For 1M context, quadratic cost is infeasible.

**Partial solutions:**

- **Sliding window attention** (Mistral): each token only attends to the last W tokens (e.g., W=4096). Linear cost. Loses long-range info.
- **Attention with sinks**: keep attention to a few "sink" tokens (typically the first few) to stabilize the distribution.
- **Interleaving layers**: some layers do local sliding attention, others do full attention.
- **State-space models** (Mamba, Jamba): non-attention alternative, linear in seq length. Starting to show up in hybrid architectures.

Used variably: Mistral uses sliding window, some Gemini variants use mixed approaches (details private), Llama 3 uses standard attention.

## Llama 3 70B Architecture (For Reference)

Putting it all together — what a real frontier block looks like:

```python
class LlamaBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model, n_heads, n_kv_heads, 
            use_rope=True,
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin, mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x
```

Same skeleton as what you built:
- LayerNorm → RMSNorm
- MHA → GQA + RoPE
- GELU FFN → SwiGLU

Llama 3 70B specifics:
- `d_model = 8192`
- `n_layers = 80`
- `n_heads = 64` (query heads)
- `n_kv_heads = 8` (grouped-query)
- `d_k = 128` per head
- `d_ff = 28672` (SwiGLU, so ~3.5× d_model)
- `vocab_size = 128,256`
- Context window: 8K → extended to 128K post-training
- Total params: ~70B, split roughly 2/3 FFN and 1/3 attention

## Why This Matters for You

If an interviewer asks "what would you change to modernize this block?" — you can answer concretely:

1. RMSNorm for speed
2. GQA for KV-cache reduction
3. RoPE for better position handling and length extrapolation
4. SwiGLU for expressivity
5. Optional: MoE for more capacity at fixed inference cost
6. Optional: sliding window attention for very long context

That's a concrete, specific answer that matches what real frontier labs ship. It demonstrates you understand not just the block, but why the modern variants exist.

## Extending This Repo

If you want to practice these upgrades, they're each small additions:

- **RMSNorm** replaces `nn.LayerNorm` — 10-minute change
- **GQA** modifies the reshape to separate Q heads from KV heads — 30-minute change
- **RoPE** requires precomputing sin/cos tables and a rotation function — 1-hour change
- **SwiGLU** adds a third linear to FeedForward — 15-minute change

None are as conceptually important as what you already built. They're efficiency and quality refinements on top of a working block.

If someone opens a PR adding these as Level 6+, I'd welcome it.
