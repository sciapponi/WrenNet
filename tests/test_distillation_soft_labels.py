"""Soft-label class remapping and CLI argv handling for distillation (issue #2)."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from birds_distillation_edge.distillation import distillation_dataset as dd


def _write_soft_labels(tmp_path, species, data):
    (tmp_path / "soft_labels.json").write_text(json.dumps(data))
    (tmp_path / "soft_labels_metadata.json").write_text(
        json.dumps({"num_classes": len(species), "target_species": species})
    )


@pytest.fixture
def no_base_dataset(monkeypatch):
    monkeypatch.setattr(dd, "create_combined_dataset", lambda **kw: [])


def test_subset_soft_labels_follow_allowed_class_order(tmp_path, no_base_dataset):
    teacher = ["Apus apus", "Bubo bubo", "Certhia familiaris", "non-bird"]
    _write_soft_labels(tmp_path, teacher, {"Bubo_bubo/a.wav": [0.1, 0.8, 0.05, 0.02]})

    ds = dd.DistillationBirdSoundDataset(
        soft_labels_path=str(tmp_path),
        allowed_bird_classes=["Certhia_familiaris", "Bubo_bubo"],
    )

    assert ds.num_classes == 3
    assert ds.get_classes() == ["Certhia_familiaris", "Bubo_bubo", "non-bird"]
    soft = ds._get_soft_label("/data/bird_sound_dataset/Bubo_bubo/a.wav")
    np.testing.assert_allclose(soft, [0.05, 0.8, 0.02])


def test_unknown_class_is_reported(tmp_path, no_base_dataset):
    _write_soft_labels(tmp_path, ["Apus apus", "non-bird"], {})
    with pytest.raises(ValueError, match="Bubo_bubo"):
        dd.DistillationBirdSoundDataset(
            soft_labels_path=str(tmp_path), allowed_bird_classes=["Bubo_bubo"]
        )


def test_distill_cli_forwards_sys_argv(monkeypatch):
    from birds_distillation_edge.cli import distill

    seen = {}
    monkeypatch.setattr(distill, "train_main", lambda args: seen.setdefault("args", args))
    monkeypatch.setattr("sys.argv", ["train_distillation.py", "data.batch_size=8"])
    distill.main()
    assert seen["args"] == ["--config-name", "distillation", "data.batch_size=8"]
