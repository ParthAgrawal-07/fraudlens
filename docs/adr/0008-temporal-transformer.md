# ADR-0008: Temporal Transformer architecture

- Status: accepted
- Date: 2026-12-15
- Story: FL-12

## Context

FL-11 gives each transaction the same user's previous 32 transactions (strictly earlier),
left-padded, with `log1p` time gaps to the current transaction, and the current
transaction as the last token (ADR-0007). The model has to read that history, score the
current transaction, ignore padding completely, and be small enough to train on a free
GPU notebook and to score one transaction on CPU in a few milliseconds (FL-16). It is
written from `torch.nn` primitives so every step can be tested and explained.

## Decision

1. **Token = feature embedding + learned time-gap encoding.** Numeric channels go through
   one linear layer; each categorical column has its own embedding (row 0 is padding and
   stays zero); they are summed into a `d_model` vector. A small MLP over the `log1p` time
   gap is added to each token.
2. **No positional encoding.** The time gap already orders the history (older tokens have
   larger gaps) and says *how old* each one is, which a slot index cannot: the same slot
   can be ten minutes or ten weeks ago. Without slot positions the output does not depend
   on how much left padding there is, which a unit test checks.
3. **Attention written out.** `softmax(Q K^T / sqrt(d_k))` with padded keys set to `-inf`
   before the softmax, so their weight is exactly zero; heads are split and merged by
   reshaping. `nn.Transformer*`, `nn.MultiheadAttention` and
   `F.scaled_dot_product_attention` are not used (a test checks; the tests use the PyTorch
   kernel only as a reference for the numbers).
4. **Pre-LayerNorm blocks** (`x + MHA(LN(x))`, `x + FFN(LN(x))`, GELU, dropout) with a final
   LayerNorm. Pre-norm trains stably without a long learning-rate warm-up and keeps the
   residual path clean, which matters with short training budgets.
5. **`[CLS]` pooling.** A learned token is prepended and never masked; the head reads its
   final vector. Every query therefore has at least one unmasked key, so no softmax row is
   all `-inf`, and a user with no history still gets a score from the current
   transaction alone.
6. **Default size:** `d_model` 64, 4 heads, 2 blocks, feed-forward 128, dropout 0.1,
   roughly 80 thousand parameters (more with large vocabularies such as e-mail domains). FL-13 can change these
   from the command line.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Sinusoidal or learned slot positions | Encode the slot, not the elapsed time; make the output depend on padding length. |
| Post-norm (original Transformer) | Needs careful warm-up; less stable for small, short runs. |
| Mean pooling over unmasked tokens | Dilutes the current transaction among its history; `[CLS]` lets attention decide. |
| Using the current token's output as the summary | Works, but ties the summary to one token's own features; `[CLS]` is the standard and testable choice. |
| LSTM or GRU as the main model | Read the history strictly in order and squeeze it into one state; attention lets the current transaction look directly at any earlier one (for example the same amount an hour ago) and gives attention weights to inspect. A GRU is kept as the FL-13 baseline so the claim is tested, not assumed. |
| `nn.TransformerEncoder` | Faster to write, but the story is to build and test each part. |

## Consequences

- Attention is quadratic in sequence length; at 33 tokens this is negligible. Longer
  histories would need a cap or a cheaper attention.
- The `-inf` mask relies on `[CLS]` being unmasked; removing `[CLS]` would need a guard
  for rows with no unmasked key.
- Per-transaction CPU latency and whether history helps at all are measured in FL-14
  against LightGBM and the GRU.
