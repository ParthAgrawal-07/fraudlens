"""FL-16: the student model, the distillation loss, ONNX export and parity, and the run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional

from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.core.layout import DataLayout
from fraudlens.models.student import (
    STUDENT_INPUTS,
    ProbabilityHead,
    StudentConfig,
    StudentModel,
    last_slots,
)
from fraudlens.training import distill, ensemble
from fraudlens.training.sequences import SequenceStore
from tests.conftest import workspace_settings

W, VOCABS = 5, (4, 3)


def _batch(b: int, s: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(b, s, dtype=torch.bool)
    pad[0, : s - 1] = True  # no history at all
    pad[1, : s // 2] = True
    return {
        "numeric": torch.randn(b, s, W, generator=g),
        "categorical": torch.randint(1, 3, (b, s, 2), generator=g),
        "time_gap": torch.rand(b, s, generator=g),
        "pad_mask": pad,
        "label": torch.zeros(b),
    }


def _student(history: int = 4) -> StudentModel:
    torch.manual_seed(0)
    return StudentModel(W, VOCABS, StudentConfig(history=history, d_model=8, hidden=8)).eval()


# --- the model ---------------------------------------------------------------------------


def test_last_slots_keeps_the_newest_history_and_the_current_transaction() -> None:
    batch = _batch(3, 10)
    cut = last_slots(batch, history=4)
    for key in STUDENT_INPUTS:
        assert cut[key].shape[1] == 5
        assert torch.equal(cut[key], batch[key][:, -5:])
    assert cut["label"] is batch["label"]
    assert last_slots(batch, history=20)["numeric"].shape[1] == 10


def test_student_ignores_what_sits_in_padding_slots() -> None:
    model = _student()
    batch = last_slots(_batch(3, 5), 4)
    with torch.no_grad():
        before = model(*(batch[k] for k in STUDENT_INPUTS))
        noisy = dict(batch)
        noisy["numeric"] = torch.where(
            batch["pad_mask"][..., None], torch.full_like(batch["numeric"], 99.0), batch["numeric"]
        )
        noisy["time_gap"] = torch.where(batch["pad_mask"], 7.0, batch["time_gap"])
        after = model(*(noisy[k] for k in STUDENT_INPUTS))
    assert before.shape == (3,)
    assert torch.allclose(before, after)


def test_student_reads_the_history() -> None:
    model = _student()
    batch = last_slots(_batch(3, 5), 4)
    with torch.no_grad():
        before = model(*(batch[k] for k in STUDENT_INPUTS))
        changed = dict(batch)
        changed["numeric"] = batch["numeric"].clone()
        changed["numeric"][2, 0] += 3.0  # a real history slot of row 2
        after = model(*(changed[k] for k in STUDENT_INPUTS))
    assert torch.equal(before[:2], after[:2])
    assert not torch.isclose(before[2], after[2])


def test_student_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="history"):
        StudentConfig(history=0)
    with pytest.raises(ValueError, match="dropout"):
        StudentConfig(dropout=1.0)


# --- the loss ------------------------------------------------------------------------------


def test_alpha_one_is_plain_bce_on_the_labels() -> None:
    logits = torch.tensor([0.3, -1.2, 2.0])
    target = torch.tensor([[1.0, 0.2], [0.0, 0.9], [1.0, 0.5]])
    loss = distill.distillation_loss(1.0, 2.0)(logits, target)
    assert loss == pytest.approx(
        float(functional.binary_cross_entropy_with_logits(logits, target[:, 0]))
    )


@pytest.mark.parametrize("soft", ["kl", "mse", "logit"])
def test_soft_loss_is_smallest_where_the_student_matches_the_teacher(soft: str) -> None:
    teacher = torch.tensor([0.1, 0.7])
    target = torch.stack([torch.zeros(2), teacher], dim=1)
    loss = distill.distillation_loss(0.0, 3.0, soft)  # type: ignore[arg-type]
    matched = torch.logit(teacher).requires_grad_()
    value = loss(matched, target)
    value.backward()  # type: ignore[no-untyped-call]
    assert matched.grad is not None
    assert torch.allclose(matched.grad, torch.zeros(2), atol=1e-6)
    assert loss(torch.logit(teacher) + 0.5, target) > value


@pytest.mark.parametrize("soft", ["kl", "mse"])
def test_unit_weights_give_the_fl16_loss(soft: str) -> None:
    logits = torch.tensor([0.3, -1.2, 2.0, -3.0])
    target = torch.tensor([[1.0, 0.2], [0.0, 0.9], [1.0, 0.5], [0.0, 0.01]])
    plain = distill.distillation_loss(0.4, 2.0, soft)(logits, target)  # type: ignore[arg-type]
    weighted = distill.distillation_loss(
        0.4,
        2.0,
        soft,  # type: ignore[arg-type]
        fraud_weight=1.0,
        top_weight=1.0,
        top_threshold=0.5,
    )(logits, target)
    hard = functional.binary_cross_entropy_with_logits(logits, target[:, 0])
    assert float(plain) == pytest.approx(float(weighted))
    assert float(distill.distillation_loss(1.0, 2.0, soft)(logits, target)) == pytest.approx(  # type: ignore[arg-type]
        float(hard)
    )


def test_fraud_and_top_weights_move_the_emphasis() -> None:
    logits = torch.tensor([-2.0, -2.0])  # both rows scored low
    target = torch.tensor([[1.0, 0.9], [0.0, 0.01]])  # the first is a fraud the teacher ranks top
    hard_plain = distill.distillation_loss(1.0, 1.0)(logits, target)
    hard_weighted = distill.distillation_loss(1.0, 1.0, fraud_weight=4.0)(logits, target)
    assert hard_weighted > hard_plain  # the missed fraud now counts more
    soft_plain = distill.distillation_loss(0.0, 1.0, "logit")(logits, target)
    soft_top = distill.distillation_loss(0.0, 1.0, "logit", top_weight=4.0, top_threshold=0.5)(
        logits, target
    )
    assert soft_top > soft_plain


def test_new_distill_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="positive"):
        distill.DistillConfig(fraud_weight=0)
    with pytest.raises(ValueError, match="top_share"):
        distill.DistillConfig(top_share=1.0)


def test_distillation_loss_checks_the_target_shape() -> None:
    with pytest.raises(ValueError, match=r"\(B, 2\)"):
        distill.distillation_loss(0.5, 2.0)(torch.zeros(3), torch.zeros(3))
    with pytest.raises(ValueError, match="alpha"):
        distill.DistillConfig(alpha=1.5)
    with pytest.raises(ValueError, match="soft"):
        distill.DistillConfig(soft="l1")  # type: ignore[arg-type]


# --- ONNX: export and parity ------------------------------------------------------------------


def test_onnx_matches_pytorch_on_1000_fixture_rows(
    sequences_data_dir: Path, tmp_path: Path
) -> None:
    store = SequenceStore.open(DataLayout(sequences_data_dir))
    meta = store.metadata
    torch.manual_seed(1)
    model = StudentModel(meta.numeric_width, meta.vocab_sizes, StudentConfig(history=6)).eval()
    rows = len(store.split("train").rows)
    dataset = distill.TeacherDataset(store, "train", np.zeros(rows), history=6)
    assert rows >= 1000

    path = distill.export_onnx(model, dataset.__getitems__([0, 1, 2]), tmp_path / "s.onnx")
    runtime = OnnxModel(path)
    assert tuple(runtime.input_names) == STUDENT_INPUTS
    assert runtime.input_shapes()["numeric"][1:] == [7, meta.numeric_width]

    worst, checked = distill.parity(model, runtime, dataset, 1000)
    assert checked == 1000
    assert worst <= 1e-4

    # the batch axis is dynamic: one row and an odd-sized batch both run
    for size in (1, 37):
        batch = dataset.__getitems__(list(range(size)))
        with torch.no_grad():
            reference = ProbabilityHead(model)(*(batch[k] for k in STUDENT_INPUTS)).numpy()
        assert runtime.predict_tensors(distill.to_numpy(batch)) == pytest.approx(
            reference, abs=1e-4
        )


def test_onnx_model_names_missing_inputs(tmp_path: Path) -> None:
    model = _student()
    path = distill.export_onnx(model, last_slots(_batch(3, 5), 4), tmp_path / "s.onnx")
    runtime = OnnxModel(path.read_bytes())
    with pytest.raises(KeyError, match="pad_mask"):
        runtime.predict_tensors({"numeric": np.zeros((1, 5, W))})


# --- the run ----------------------------------------------------------------------------------


def test_distill_run_trains_exports_registers_and_reports(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy)
    ensemble.run(settings, ensemble.EnsembleConfig(sequence_model="gru", folds=3, device="cpu"))
    config = distill.DistillConfig(
        student=StudentConfig(d_model=8, hidden=8, mlp_hidden=16),
        epochs=1,
        device="cpu",
        latency_samples=10,
    )
    outcome = distill.run(settings, config)

    assert outcome.parity_rows == 1000
    assert outcome.parity_max_abs <= 1e-4
    assert set(outcome.latency) == {"teacher", "student (onnx)", "student (pytorch)"}
    assert all(v.samples == 10 for v in outcome.latency.values())
    assert 0.0 <= outcome.student.pr_auc <= 1.0
    assert outcome.model_version == "1"

    runtime, card = MlflowModelRegistry(settings.mlflow_tracking_uri).load_student(
        distill.REGISTERED_MODEL, "1"
    )
    assert card["history"] == 8  # the fixture's sequences hold 8 slots of history
    assert card["sequence_slots"] == 9
    assert card["inputs"] == list(STUDENT_INPUTS)
    assert card["teacher"][ensemble.SEQUENCE_INPUT] == "gru seeds 1"
    shapes = runtime.input_shapes()
    assert shapes == OnnxModel(outcome.onnx_path).input_shapes()
    assert shapes["time_gap"][1] == 9

    report = (settings.reports_dir / distill.REPORT_FILE).read_text(encoding="utf-8")
    assert "Student, ONNX Runtime" in report
    assert "The test split is not used here" in report
    assert "fraudlens-student (val late half)" in (
        settings.reports_dir / "model_comparison.md"
    ).read_text(encoding="utf-8")


def test_distill_needs_the_teacher_scores(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy)
    with pytest.raises(FileNotFoundError, match="make ensemble"):
        distill.run(settings, distill.DistillConfig(epochs=1, device="cpu"), use_mlflow=False)
