"""FL-12: the from-scratch Temporal Transformer on CPU (shapes, masking, padding, overfit)."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional

import fraudlens.models.embeddings as embeddings_module
import fraudlens.models.transformer as transformer_module
from fraudlens.core.layout import DataLayout
from fraudlens.models import (
    EncoderBlock,
    FeatureEmbedding,
    MultiHeadAttention,
    ScaledDotProductAttention,
    TemporalTransformer,
    TimeGapEncoding,
    TransformerConfig,
)
from fraudlens.models.transformer import forward_batch
from fraudlens.training.sequences import SequenceDataset, SequenceStore

W, VOCABS = 6, (5, 4)
CONFIG = TransformerConfig(d_model=16, n_heads=4, n_layers=2, d_ff=32, dropout=0.0)


def make_batch(
    batch: int = 3, max_len: int = 5, lengths: list[int] | None = None, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Random sequences, left-padded: ``lengths[i]`` real history slots plus the current row."""
    gen = torch.Generator().manual_seed(seed)
    lengths = lengths if lengths is not None else [0, 2, max_len][:batch]
    seq = max_len + 1
    pad = torch.ones(batch, seq, dtype=torch.bool)
    for i, length in enumerate(lengths):
        pad[i, seq - 1 - length :] = False
    numeric = torch.randn(batch, seq, W, generator=gen)
    categorical = torch.stack(
        [torch.randint(1, size, (batch, seq), generator=gen) for size in VOCABS], dim=-1
    )
    time_gap = torch.rand(batch, seq, generator=gen) * 10
    time_gap[:, -1] = 0.0
    numeric[pad] = 0.0
    categorical[pad] = 0
    time_gap[pad] = 0.0
    return {"numeric": numeric, "categorical": categorical, "time_gap": time_gap, "pad_mask": pad}


def model(seed: int = 0, config: TransformerConfig = CONFIG) -> TemporalTransformer:
    torch.manual_seed(seed)
    return TemporalTransformer(W, VOCABS, config).eval()


def test_output_is_one_logit_per_sequence() -> None:
    batch = make_batch()
    logits = forward_batch(model(), batch)
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_component_shapes() -> None:
    batch = make_batch(batch=2, max_len=4, lengths=[1, 4])
    emb = FeatureEmbedding(W, VOCABS, 16)(batch["numeric"], batch["categorical"])
    assert emb.shape == (2, 5, 16)
    assert TimeGapEncoding(16)(batch["time_gap"]).shape == (2, 5, 16)
    x = torch.randn(2, 6, 16)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    out, weights = MultiHeadAttention(16, 4)(x, mask)
    assert out.shape == (2, 6, 16)
    assert weights.shape == (2, 4, 6, 6)
    out, weights = EncoderBlock(16, 4, 32, 0.0)(x, mask)
    assert out.shape == (2, 6, 16)
    pooled, all_weights = model().encode(**batch)
    assert pooled.shape == (2, 16)
    assert len(all_weights) == CONFIG.n_layers
    assert all(w.shape == (2, 4, 6, 6) for w in all_weights)  # T = S + 1 with [CLS]


def test_attention_matches_the_formula_and_torch_reference() -> None:
    gen = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(2, 3, 5, 4, generator=gen) for _ in range(3))
    mask = torch.tensor([[False, False, True, True, False], [False] * 5])
    out, weights = ScaledDotProductAttention()(q, k, v, mask)
    scores = q @ k.transpose(-2, -1) / math.sqrt(4)
    scores = scores.masked_fill(mask[:, None, None, :], float("-inf"))
    assert torch.allclose(weights, torch.softmax(scores, dim=-1))
    reference = functional.scaled_dot_product_attention(q, k, v, attn_mask=~mask[:, None, None, :])
    assert torch.allclose(out, reference, atol=1e-6)


def test_masked_keys_get_exactly_zero_attention_weight() -> None:
    batch = make_batch(batch=3, max_len=5, lengths=[0, 2, 5])
    _, weights = model().encode(**batch)
    key_pad = torch.cat([torch.zeros(3, 1, dtype=torch.bool), batch["pad_mask"]], dim=1)
    for w in weights:
        masked = w.masked_select(key_pad[:, None, None, :].expand_as(w))
        assert (masked == 0).all()
        assert torch.allclose(w.sum(dim=-1), torch.ones_like(w.sum(dim=-1)))


def test_values_at_padded_positions_do_not_change_the_output() -> None:
    batch = make_batch(batch=3, max_len=6, lengths=[0, 3, 6])
    net = model()
    before = forward_batch(net, batch)
    noisy = {key: value.clone() for key, value in batch.items()}
    pad = batch["pad_mask"]
    noisy["numeric"][pad] = torch.randn_like(noisy["numeric"][pad]) * 100
    noisy["categorical"][pad] = 1
    noisy["time_gap"][pad] = 42.0
    assert torch.allclose(forward_batch(net, noisy), before, atol=1e-5)


def test_output_is_invariant_to_padding_length() -> None:
    short = make_batch(batch=2, max_len=3, lengths=[1, 3], seed=4)
    extra = 5
    long = {
        "numeric": torch.cat([torch.zeros(2, extra, W), short["numeric"]], dim=1),
        "categorical": torch.cat(
            [torch.zeros(2, extra, len(VOCABS), dtype=torch.long), short["categorical"]], dim=1
        ),
        "time_gap": torch.cat([torch.zeros(2, extra), short["time_gap"]], dim=1),
        "pad_mask": torch.cat([torch.ones(2, extra, dtype=torch.bool), short["pad_mask"]], dim=1),
    }
    net = model()
    assert torch.allclose(forward_batch(net, short), forward_batch(net, long), atol=1e-5)


def test_the_current_transaction_and_its_history_change_the_output() -> None:
    batch = make_batch(batch=1, max_len=4, lengths=[4])
    net = model()
    base = forward_batch(net, batch)
    current = {key: value.clone() for key, value in batch.items()}
    current["numeric"][:, -1] += 3.0
    history = {key: value.clone() for key, value in batch.items()}
    history["numeric"][:, 0] += 3.0
    assert not torch.allclose(forward_batch(net, current), base)
    assert not torch.allclose(forward_batch(net, history), base)


def test_a_tiny_model_can_overfit_64_examples() -> None:
    torch.manual_seed(0)
    batch = make_batch(batch=64, max_len=6, lengths=[i % 7 for i in range(64)], seed=3)
    labels = (torch.arange(64) % 2).float()
    net = TemporalTransformer(W, VOCABS, CONFIG).train()
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(300):
        optimiser.zero_grad()
        loss = functional.binary_cross_entropy_with_logits(forward_batch(net, batch), labels)
        loss.backward()
        optimiser.step()
    net.eval()
    predictions = (forward_batch(net, batch) > 0).float()
    assert loss.item() < 0.05
    assert (predictions == labels).all()


def test_no_builtin_transformer_or_attention_modules() -> None:
    net = model()
    forbidden = (nn.Transformer, nn.TransformerEncoder, nn.TransformerEncoderLayer)
    assert not any(isinstance(m, (*forbidden, nn.MultiheadAttention)) for m in net.modules())
    for module in (transformer_module, embeddings_module):
        source = inspect.getsource(module)
        code = "\n".join(
            line for line in source.splitlines() if not line.strip().startswith(('"', "``", "No "))
        )
        assert "nn.Transformer" not in code
        assert "nn.MultiheadAttention" not in code
        assert "scaled_dot_product_attention(" not in code


def test_padding_embedding_rows_stay_zero() -> None:
    emb = FeatureEmbedding(0, (4,), 8)
    out = emb(torch.zeros(1, 2, 0), torch.tensor([[[0], [2]]]))
    assert torch.equal(out[0, 0], torch.zeros(8))
    assert not torch.equal(out[0, 1], torch.zeros(8))


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        TransformerConfig(d_model=10, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        TransformerConfig(dropout=1.0)
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(10, 3)
    assert TransformerConfig().params()["n_layers"] == 2


def test_runs_on_real_dataset_batches(sequences_data_dir: Path) -> None:
    store = SequenceStore.open(DataLayout(sequences_data_dir))
    dataset = SequenceDataset(store, "val")
    batch = dataset.__getitems__(list(range(16)))
    net = TemporalTransformer(store.metadata.numeric_width, store.metadata.vocab_sizes, CONFIG)
    assert forward_batch(net.eval(), batch).shape == (16,)
