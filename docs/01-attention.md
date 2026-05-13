# Level 1: Scaled Dot-Product Attention

## The Operation

```
attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V
```

Three tensors in, one tensor out. That's the whole thing. But every piece of that formula is doing something specific, and getting any one of them wrong produces subtly broken code that might still pass shape-level tests.

## The Intuition: Soft Dictionary Lookup

Think of a Python dict:

```python
d = {"cat": 5, "dog": 7, "bird": 3}
d["cat"]  # → 5
```

You have a **query** (`"cat"`), you compare it to **keys** (`"cat"`, `"dog"`, `"bird"`), and when there's a match, you return the corresponding **value** (`5`).

Attention is exactly this, but **soft**: instead of matching exactly one key, you get a weighted blend of all values based on how well each key matches the query.

```
query  →  compare to all keys  →  softmax → weighted sum of values
```

In the LLM case, each token has its own query, key, and value vectors. So for every token, you're asking: "given what I'm looking for, how should I blend together the values from everywhere in the sequence?"

## Why Q, K, V Are Three Separate Things

The naive thing is to compare tokens directly to each other (just use the raw embeddings). That almost works — but it couples two different roles:

- The role of being a **query** ("what am I looking for?") 
- The role of being a **key** ("what do I offer to be matched against?")

These are asymmetric. A noun's key should advertise "I'm a subject." Its query, when it's deciding what to look for, should say "I want modifiers." Different questions. Different projections.

And there's a third role — **value** — that's what actually gets returned once matching is decided. Keeping V separate from K lets the model match on one kind of signal (say, grammatical role) and return a different kind of content (say, semantic meaning).

So: three separate learned linear projections from the input. Same input, three different lenses.

The names come from information retrieval systems (database lookup), not linguistics. Attention heads turn out to implement linguistic operations in practice, but that's emergent from training, not designed-in.

## Why the Scaling Factor

If Q and K have `d_k` dimensions and roughly independent components, the dot product `Q · K` has variance that scales with `d_k`. For `d_k = 64`, raw scores can easily be 10+ in magnitude.

Softmax of large inputs saturates: one value becomes ~1.0, all others become ~0. That kills gradients. Training stalls.

Dividing by `√d_k` normalizes the variance back to ~1, keeping softmax in its useful range where gradients flow.

## The Masking Rule

Mask **before** softmax, not after.

```python
# Wrong:
attn = F.softmax(scores, dim=-1)
attn = attn.masked_fill(mask, float('-inf'))   # attn is no longer a valid distribution

# Right:
scores = scores.masked_fill(mask, float('-inf'))
attn = F.softmax(scores, dim=-1)                # masked positions → 0 after softmax
```

Setting score to `-inf` before softmax makes that position's probability exactly 0 (because `exp(-inf) = 0`). The unmasked positions still form a valid probability distribution over the non-masked keys.

## Shape Cheatsheet

```
Q, K, V: (..., seq, d_k)        -- leading dims broadcast over batch, heads
Q @ K^T: (..., seq, seq)        -- score for every (query, key) pair
softmax: (..., seq, seq)        -- each query's attention distribution
@ V:     (..., seq, d_k)        -- weighted blend of values per query
```

## Common Bugs

1. **Forgetting `.transpose(-2, -1)` on K.** You need `Q @ K^T`, not `Q @ K`.
2. **Masking after softmax.** The mask must be applied to raw scores.
3. **Forgetting the scaling.** Without `/ √d_k`, training becomes unstable at higher dimensions.
4. **Assigning the result forgot.** `scores.masked_fill(mask, -inf)` returns a new tensor; if you don't assign it, the mask does nothing.

## Return Value Contract

Your function returns `(output, attn_weights)`:

- `output` is the weighted blend of V vectors — the thing you pass to the next layer.
- `attn_weights` is the probability distribution — useful for interpretability, visualization, tests.
