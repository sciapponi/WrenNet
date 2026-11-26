import json

import soundfile as sf
import torch

from wrennet.data import BirdAudioDataset, SoftLabelStore


def make_wav(path, sample_rate: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = 0.1 * torch.sin(torch.arange(1600, dtype=torch.float32))
    sf.write(str(path), waveform.numpy(), sample_rate)


def test_dataset_selects_classes_and_remaps_soft_labels(tmp_path) -> None:
    root = tmp_path / "birds"
    for name in ("Apus_apus", "Bubo_bubo"):
        make_wav(root / name / "a.wav")
        make_wav(root / name / "b.wav")
    no_birds = tmp_path / "no_birds"
    make_wav(no_birds / "silence.wav")

    soft_dir = tmp_path / "soft"
    soft_dir.mkdir()
    values = {
        "Apus_apus/a.wav": [0.7, 0.2, 0.1],
        "Apus_apus/b.wav": [0.7, 0.2, 0.1],
        "Bubo_bubo/a.wav": [0.2, 0.7, 0.1],
        "Bubo_bubo/b.wav": [0.2, 0.7, 0.1],
    }
    (soft_dir / "soft_labels.json").write_text(json.dumps(values))
    (soft_dir / "soft_labels_metadata.json").write_text(
        json.dumps({"target_species": ["Apus_apus", "Bubo_bubo", "non-bird"]})
    )

    dataset = BirdAudioDataset(
        root=root,
        classes=["Bubo_bubo", "Apus_apus"],
        subset="train",
        sample_rate=8000,
        clip_duration=0.2,
        no_birds_dir=no_birds,
        soft_labels=soft_dir,
    )
    assert dataset.output_classes == ["Bubo_bubo", "Apus_apus", "no_birds"]
    assert len(dataset) == 3
    waveform, label, soft = dataset[0]
    assert waveform.shape == (1600,)
    assert label == 0
    assert torch.allclose(soft, torch.tensor([0.7, 0.2, 0.1]), atol=1e-6)


def test_soft_label_store_rejects_bad_length(tmp_path) -> None:
    soft_dir = tmp_path / "soft"
    soft_dir.mkdir()
    (soft_dir / "soft_labels.json").write_text(json.dumps({"a.wav": [0.5, 0.5]}))
    (soft_dir / "soft_labels_metadata.json").write_text(
        json.dumps({"target_species": ["A", "B", "C"]})
    )
    store = SoftLabelStore(soft_dir, ["A", "B"], include_no_birds=False)
    try:
        store.get("a.wav", 0, 2)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for mismatched soft-label length")
