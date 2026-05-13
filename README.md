# Transformer Block From Scratch

**Build the core unit of every modern LLM, one level at a time, driven by tests.**

Many people see LLMs as a magic black box. At the architecture level, they're simpler than they look. The core of every modern LLM - GPT, Claude, Gemini, Llama - is a **transformer block**. Stack one transformer block N times (typically 12 to 80), add an embedding layer at the input and an output head at the output, and you have a working ChatGPT-style LLM. That's the whole recipe.

This repo is a hands-on exercise to build that core unit from scratch, in PyTorch, in a weekend. You fill in five small pieces, run tests after each, and at the end you have a fully working pre-norm transformer block.

## What You'll Understand After

- What a "model with 70B parameters" actually means - where do those parameters live? (Mostly inside the transformer block's MLPs, and you'll see exactly why.)
- What "context window" means - and what in the architecture defines it. (Hint: it's about attention and the KV-cache, and you'll build both.)
- Why Q, K, V exist as three separate things instead of one
- How multi-head attention's reshape dance actually works
- What pre-norm is and why modern LLMs switched to it from the original 2017 design
- What the causal mask is doing and why it's what turns parallel self-attention into autoregressive generation

It's not a training pipeline. It's not a full LLM. It's one block, done well, with the conceptual explanations that usually get hand-waved.

## Why This Exercise

Reading about transformers and implementing one are different skills. You can nod along to "attention is softmax(QK^T/√d)V" for years and still not know:

- Why the three projection matrices exist
- What shape everything is at every step
- Why LayerNorm is wrapped around sublayers twice
- What the causal mask actually blocks

Working through this repo forces those questions into your hands. ~3 hours of focused work is enough.

## What You'll Build

```
         x  (input, shape: [B, S, d_model])
         │
         ├──────────────────────────────────┐ residual
         ▼                                  │
      LayerNorm                             │
         │                                  │
         ▼                                  │
    Multi-Head                              │
     Attention                              │
     (+ causal mask)                        │
         │                                  │
         + ─────────────────────────────────┘
         │
         ├──────────────────────────────────┐ residual
         ▼                                  │
      LayerNorm                             │
         │                                  │
         ▼                                  │
      Feed-Forward (MLP)                    │
         │                                  │
         + ─────────────────────────────────┘
         │
         ▼
      output  (shape: [B, S, d_model])
```

A single pre-norm decoder block. Same shape as GPT-2, GPT-3, and (with minor swaps) Llama, Gemini, and Claude.

## Understanding the Shape `[B, S, d_model]`

Before we dive in, let's make that notation concrete.

Imagine you want to run the model on two sentences at once:

- Sentence 1: `"The cat sat"` - 3 tokens
- Sentence 2: `"A dog ran"` - 3 tokens

The input to any transformer block is a tensor of shape `[B, S, d_model]`, where:

| Dimension | Meaning | Example value | What it represents |
|---|---|---|---|
| **B** (batch) | How many sequences at once | 2 | We're processing 2 sentences in parallel (for GPU efficiency) |
| **S** (seq_len) | How many tokens per sequence | 3 | Each sentence has 3 tokens |
| **d_model** | How many numbers per token | 4 (in this example), 4096 in real LLMs | Each token is represented as a d_model-dimensional vector |

So for this toy example, the input tensor has shape `[2, 3, 4]` - literally 2×3×4 = 24 floating-point numbers. You can picture it as a stack of two 3×4 matrices:

```
Sentence 1 ("The cat sat"):
  Position 0 ("The"): [0.1, 0.2, 0.3, 0.4]    ← d_model=4 numbers
  Position 1 ("cat"): [0.5, 0.1, 0.8, 0.2]
  Position 2 ("sat"): [0.3, 0.7, 0.1, 0.9]

Sentence 2 ("A dog ran"):
  Position 0 ("A"):   [0.2, 0.1, 0.6, 0.5]
  Position 1 ("dog"): [0.9, 0.3, 0.1, 0.4]
  Position 2 ("ran"): [0.4, 0.5, 0.2, 0.8]
```

So `x[1, 2, :]` would be the 4-dim vector for `"ran"` (sentence index 1, position 2, all d_model features).

These vectors didn't start as those specific numbers - they come from an **embedding layer** (a learned `[vocab_size, d_model]` lookup table). The tokenizer converts text to integer IDs (`"cat"` → 2415), the embedding layer converts integer IDs to `d_model`-dim vectors. That's step 1 of any LLM, just before the transformer blocks.

### Context Window, Explained

The **context window** is the maximum value of `S` the model can handle.

- Llama 3 8B: context window = 8192 (early), extended to 128K later
- Gemini 1.5 Pro: context window = 2M
- Your prompt + generated output combined must fit in `S ≤ context_window`

What defines it in the architecture?

- **Attention is O(S²)** - doubling `S` quadruples compute. So longer context is expensive.
- **KV-cache memory grows linearly with S** - storing K and V for every past token for every layer. For a big model at 200K context, this is gigabytes per request.
- **Positional encoding** - the model needs to understand position up to some max `S`. With older absolute position embeddings, you literally can't extend past what was trained. With RoPE (rotary position embedding), you can extrapolate somewhat, which is how context windows got so big.

So "context window" isn't a fixed architectural property - it's a combination of how long the model was trained for, how much KV-cache memory you can afford to pay for at inference, and which positional scheme was used.

### Model Parameters, Explained

When you hear "Llama 3 70B has 70 billion parameters," those parameters are almost entirely inside the transformer blocks you're about to build. The breakdown for Llama 3 70B:

| Component | Params | % |
|---|---|---|
| Token embedding (lookup table) | ~1.05B | 1.5% |
| 80× transformer blocks | ~68B | 97% |
|   — attention projections per block | ~200M each | — |
|   — MLP per block | ~650M each | — |
| Final LayerNorm | ~8K | ~0% |
| Output head (tied to embedding) | 0 extra | 0% |

**97% of a model's parameters live in the stack of transformer blocks.** About two-thirds of that is in the MLPs (feed-forward networks), one-third in the attention projections.

Once you've built one block and counted its parameters, you'll understand exactly where the scale comes from. Llama 3 70B isn't a fundamentally different thing from what you're about to build - it's 80 copies of it, with `d_model=8192` and `num_heads=64`, plus some efficiency upgrades that are detailed in `docs/04-modern-upgrades.md`.

## Setup

```bash
git clone https://github.com/buffalotechrider/transformer-block-from-scratch
cd transformer-block-from-scratch
pip install -r requirements.txt
```

Verify your environment:

```bash
python -m pytest tests.py -v
```

All 20 tests should fail with `NotImplementedError`. That's your starting line.

## The Five Levels

Each level is a small, testable piece. Implement them in order. After each, run the tests for that level:

```bash
python -m pytest tests.py -v -k "TestLevel1"
```

| Level | What you implement | Target time |
|---|---|---|
| 1 | `scaled_dot_product_attention` | 10 min |
| 2 | `MultiHeadAttention` module | 20 min |
| 3 | `FeedForward` module | 5 min |
| 4 | `TransformerBlock` module (assembles the above) | 10 min |
| 5 | `causal_mask` + integration test | 5 min |

Total: ~50 minutes if everything clicks, 2-3 hours with the usual amount of debugging.

### Level 1: Scaled Dot-Product Attention

Implement the core operation:

```
attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V
```

This is the piece that lets tokens look at each other. For every query token, you compute a weighted blend of all value vectors, where the weights come from matching queries against keys.

**Shape walkthrough** (for our `"The cat sat"` example with `d_k=4`):

```
Q: [2, 3, 4]  - 2 sequences, 3 tokens each, 4-dim query per token
K: [2, 3, 4]  - same structure, the keys
V: [2, 3, 4]  - same structure, the values

Q @ K^T:      [2, 3, 3]  — for each query, a score against every key
softmax:      [2, 3, 3]  — each row is a probability distribution
... @ V:      [2, 3, 4]  — weighted blend of values per query
```

So for sentence 1 at position 2 (`"sat"`), you get a vector that's a blend of all three tokens' value vectors, weighted by how much `"sat"`'s query matches each token's key. The model decides — through learned weights — how much `"sat"` should "pay attention to" each other position.

Key subtleties:
- The `/ √d_k` scaling prevents softmax saturation at high dimensions
- The mask is applied **before** softmax (set masked positions to `-inf` so softmax gives 0)

→ See [docs/01-attention.md](docs/01-attention.md) for the conceptual walkthrough.

### Level 2: Multi-Head Attention

One attention operation learns one kind of "routing pattern" between positions. Multi-head attention runs `num_heads` attention operations in parallel, each with its own learned projections.

**Concrete setup** (for a small example):
```
d_model   = 16      (each token's vector has 16 dims)
num_heads = 4       (run 4 parallel attention heads)
d_k       = d_model / num_heads = 4   (each head works in 4-dim space)
```

Think of the 16-dim vector as being sliced into 4 chunks of 4 dims, with each head operating on one chunk's worth of "view" into the token. Different heads learn different specializations — one might track syntactic dependencies, another coreference, another entity mentions.

The implementation trick: use one big `(d_model, d_model)` projection, then reshape to `(B, num_heads, S, d_k)`. Same parameter count as separate per-head projections, but one matrix multiply instead of many. Fast on GPUs.

**Shape walkthrough** (for our `[2, 3, 16]` input with 4 heads):
```
x:                           [2, 3, 16]
W_q(x):                      [2, 3, 16]
view to (B, S, num_heads, d_k): [2, 3, 4, 4]
transpose(1, 2):             [2, 4, 3, 4]   ← heads next to batch, for parallel attention
scaled_dot_product_attention: [2, 4, 3, 4]   ← each head produces its own output
transpose(1, 2):             [2, 3, 4, 4]
view back to (B, S, d_model): [2, 3, 16]    ← heads concatenated in the last dim
W_o(x):                      [2, 3, 16]    ← final mix across heads
```

→ See [docs/02-multi-head.md](docs/02-multi-head.md) for the reshape mechanics.

### Level 3: Feed-Forward Network

Per-token 2-layer MLP:

```
FFN(x) = Linear(GELU(Linear(x)))
```

Default hidden dim is `4 * d_model`. This is where most of the model's parameters and "knowledge" live. Attention handled cross-token communication; the FFN handles per-token transformation.

Key intuition: for each token, the same MLP is applied independently. No cross-token mixing here. It's pure per-token computation - take a d_model vector in, produce a d_model vector out.

### Level 4: Transformer Block

Assemble the block in pre-norm style:

```
x = x + self.attn(self.ln1(x), mask=mask)   # attention sublayer with residual
x = x + self.ffn(self.ln2(x))                # FFN sublayer with residual
```

Two sublayers, each wrapped in LayerNorm + residual. Note the pattern is `x + sublayer(norm(x))`, not `norm(x + sublayer(x))` - that's the pre-norm vs. post-norm difference, and it matters for training stability at depth.

You need **two** separate `nn.LayerNorm` modules (one per sublayer) - each has its own learned scale and shift parameters.

→ See [docs/03-block.md](docs/03-block.md) for why pre-norm beat post-norm.

### Level 5: Causal Mask

```python
def causal_mask(seq_len):
    return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
```

For `seq_len=4`:

```
[[F, T, T, T],    ← position 0 sees only position 0
 [F, F, T, T],    ← position 1 sees positions 0-1
 [F, F, F, T],    ← position 2 sees positions 0-2
 [F, F, F, F]]    ← position 3 sees positions 0-3
```

True means "masked out." Position `i` can only attend to positions `0..i`. This is what makes the model autoregressive — during training, the model predicting token `t+1` can't "cheat" by looking at actual token `t+1`. During generation, the same mask means the model only uses tokens already generated.

The integration test verifies that modifying the last token doesn't change earlier token outputs — the classic causal-mask correctness check.

## What "Done" Looks Like

When all 20 tests pass, you have a transformer block that:

- Implements scaled dot-product attention correctly, including masking
- Performs multi-head attention with proper reshaping
- Uses pre-norm residual structure
- Enforces causal attention via the upper-triangular mask
- Can be stacked — three blocks in sequence works out of the box

That's the functional core of GPT-2. Real frontier models (Llama 3, Gemini, Claude) add about six more refinements on top — see [docs/04-modern-upgrades.md](docs/04-modern-upgrades.md).

## Approach Tips

1. **Write the shape trace before the code.** For every line, note input shape → output shape. This saves more time than any other habit.
2. **Use assertions during development.** `assert Q.shape == (B, num_heads, S, d_k)` catches reshape bugs at the point of failure, not three levels later.
3. **Implement and test one level at a time.** Don't build everything then debug backward.
4. **When attention produces nonsense, print the intermediate values.** Shape-correct code can be semantically wrong (see the mask-ordering gotcha in Level 1).

## Common Bugs

The bugs I hit building this fall into the same pattern: **calling a PyTorch op that returns a new tensor, and discarding the result**.

```python
# Wrong - returns new tensor, original unchanged
Q.view(B, S, num_heads, d_k).transpose(1, 2)
scores.masked_fill(mask, float('-inf'))

# Right — assign the result back
Q = Q.view(B, S, num_heads, d_k).transpose(1, 2)
scores = scores.masked_fill(mask, float('-inf'))
```

Python won't warn you. Tests that check shapes will still pass — you'll silently run a subtly wrong computation. The integration test in Level 5 catches it, but debugging a level-5 failure when the real bug is in level 2 is annoying.

Other common ones:

- Mask applied **after** softmax instead of before → invalid probability distribution
- Using `F.layer_norm` (functional, no learned params) instead of `nn.LayerNorm` modules
- Calling `.forward(x)` directly instead of `module(x)`
- Forgetting `.contiguous()` before `.view()` after a `.transpose()`

## After This Repo

This repo stops at one block. If you want the full LLM:

- **[Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT)** - add training, tokenization, and the full model stack
- **[Karpathy's minbpe](https://github.com/karpathy/minbpe)** - implement the BPE tokenizer
- **[Karpathy's lets-build-gpt YouTube video](https://youtu.be/kCc8FmEb1nY)** - the end-to-end walkthrough
- **[Angelos's llm-from-scratch](https://github.com/angelos-p/llm-from-scratch)** - another take on building the full thing

For the conceptual side of what you just built:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - the original 2017 paper
- [3Blue1Brown's transformer series](https://www.youtube.com/watch?v=wjZofJX0v4M) - the best visual explanation
- My blog post: [A transformer block from scratch: what I didn't understand until I built one](https://buffalotechrider.github.io/posts/2026/05/transformer-from-scratch/)

## License

MIT. Take it, fork it, remix it.
