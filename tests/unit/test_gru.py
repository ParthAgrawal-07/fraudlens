"""FL-13: the GRU baseline (shapes, padding, alignment, the model factory)."""

from __future__ import annotations

import pytest
import torch

from fraudlens.models import GruClassifier, GruConfig, TemporalTransformer, build_model
from fraudlens.models.factory import MODEL_NAMES, model_config
from fraudlens.models.gru import left_to_right_aligned
from tests.unit.test_transformer import VOCABS, W, make_batch

CONFIG = GruConfig(d_model=16, hidden=12, n_layers=2, dropout=0.0)


def gru(seed: int = 0) -> GruClassifier:
    torch.manual_seed(seed)
    return GruClassifier(W, VOCABS, CONFIG).eval()


def test_output_is_one_logit_per_sequence() -> None:
    out = gru()(**make_batch(batch=3, max_len=5))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_alignment_moves_real_tokens_to_the_front_in_order() -> None:
    tokens = torch.arange(1, 7, dtype=torch.float32).reshape(1, 6, 1).repeat(2, 1, 1)
    pad = torch.tensor([[True, True, True, False, False, False], [False] * 6])
    aligned = left_to_right_aligned(tokens, pad)
    assert aligned[0, :3, 0].tolist() == [4.0, 5.0, 6.0]
    assert aligned[1, :, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_padded_values_do_not_change_the_output() -> None:
    batch = make_batch(batch=3, max_len=5)
    noisy = {key: value.clone() for key, value in batch.items()}
    pad = noisy["pad_mask"]
    noisy["numeric"][pad] = 99.0
    noisy["time_gap"][pad] = 7.0
    noisy["categorical"][pad] = 2
    model = gru()
    assert torch.allclose(model(**batch), model(**noisy), atol=1e-6)


def test_more_left_padding_does_not_change_the_output() -> None:
    short = make_batch(batch=2, max_len=3, lengths=[1, 3], seed=4)
    pad_cols = 4
    long = {
        "numeric": torch.cat([torch.zeros(2, pad_cols, W), short["numeric"]], dim=1),
        "categorical": torch.cat(
            [torch.zeros(2, pad_cols, len(VOCABS), dtype=torch.long), short["categorical"]], 1
        ),
        "time_gap": torch.cat([torch.zeros(2, pad_cols), short["time_gap"]], dim=1),
        "pad_mask": torch.cat([torch.ones(2, pad_cols, dtype=torch.bool), short["pad_mask"]], 1),
    }
    model = gru()
    assert torch.allclose(model(**short), model(**long), atol=1e-6)


def test_history_changes_the_output() -> None:
    batch = make_batch(batch=1, max_len=4, lengths=[4], seed=1)
    other = {key: value.clone() for key, value in batch.items()}
    other["numeric"][0, 0] += 3.0
    model = gru()
    assert not torch.allclose(model(**batch), model(**other))


def test_factory_builds_both_kinds_with_defaults_and_overrides() -> None:
    transformer = build_model("transformer", W, VOCABS, {"d_model": 16, "n_heads": 2})
    assert isinstance(transformer, TemporalTransformer)
    model = build_model("gru", W, VOCABS, {"hidden": 8})
    assert isinstance(model, GruClassifier)
    assert model.config.hidden == 8
    assert model_config("gru", {}).params() == GruConfig().params()
    assert set(MODEL_NAMES) == {"transformer", "gru"}
    with pytest.raises(ValueError, match="unknown"):
        build_model("lstm", W, VOCABS, {})  # type: ignore[arg-type]


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="hidden"):
        GruConfig(hidden=0)
    with pytest.raises(ValueError, match="dropout"):
        GruConfig(dropout=1.0)
