"""BirdNET confidences -> distillation target (W1)."""
import pytest

torch = pytest.importorskip("torch")

from birds_distillation_edge.losses.teacher_target import (
    birdnet_teacher_distribution,
    masked_kl,
)


def test_confident_species_stays_dominant_after_softening():
    # Old behaviour: softmax([0.9, 0.05, 0.05] / 3) -> ~[0.40, 0.30, 0.30]
    # New: p^(1/T) normalised -> ~[0.57, 0.22, 0.22]
    p = torch.tensor([[0.9, 0.05, 0.05]])
    q = torch.softmax(torch.log(p) / 3.0, dim=1)
    assert q[0].tolist() == pytest.approx([0.565, 0.217, 0.217], abs=0.005)


def test_weak_detections_favour_background():
    # Two species at 0.02 / 0.01, last column = non-bird (stored value ignored).
    # Normalising the raw confidences would claim "67% species A";
    # with the background mass prod(1 - c) the background wins.
    conf = torch.tensor([[0.02, 0.01, 0.5]])
    target, valid = birdnet_teacher_distribution(conf, temperature=3.0)
    assert valid.tolist() == [True]
    assert target[0, 2].item() == pytest.approx(0.67, abs=0.01)
    assert target[0].sum().item() == pytest.approx(1.0)


def test_strong_detection_beats_background():
    conf = torch.tensor([[0.9, 0.0, 0.0]])
    target, _ = birdnet_teacher_distribution(conf, temperature=1.0)
    assert target[0].argmax().item() == 0
    assert target[0, 0].item() == pytest.approx(0.9 / 1.0, abs=0.01)


def test_rows_without_teacher_are_skipped():
    conf = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.1, 0.0]])
    target, valid = birdnet_teacher_distribution(conf, temperature=2.0)
    assert valid.tolist() == [False, True]

    student = torch.log_softmax(torch.zeros(2, 3), dim=1)
    loss = masked_kl(student, target, valid)
    only_valid = masked_kl(student[1:], target[1:], valid[1:])
    assert loss.item() == pytest.approx(only_valid.item())
