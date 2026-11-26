from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def _normalize(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _audio_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS)


def load_audio(path: Path, sample_rate: int, clip_duration: int | float) -> torch.Tensor:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Audio loading needs soundfile: pip install soundfile") from exc
    data, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T).float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_sr != sample_rate:
        length = int(round(waveform.size(1) * sample_rate / source_sr))
        waveform = torch.nn.functional.interpolate(
            waveform.unsqueeze(0), size=max(1, length), mode="linear", align_corners=False
        ).squeeze(0)
    target = int(sample_rate * clip_duration)
    waveform = waveform.squeeze(0)
    if waveform.numel() > target:
        waveform = waveform[:target]
    elif waveform.numel() < target:
        waveform = torch.nn.functional.pad(waveform, (0, target - waveform.numel()))
    return waveform.float()


def _split_items(items: list[Path], seed: int) -> dict[str, list[Path]]:
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    val_size = max(1, int(0.15 * len(shuffled)))
    test_size = max(1, int(0.15 * len(shuffled)))
    train_size = max(1, len(shuffled) - val_size - test_size)
    return {
        "train": shuffled[:train_size],
        "val": shuffled[train_size:train_size + val_size],
        "test": shuffled[train_size + val_size:train_size + val_size + test_size],
    }


class SoftLabelStore:
    def __init__(
        self,
        path: str | Path,
        classes: Iterable[str],
        include_no_birds: bool,
    ) -> None:
        directory = Path(path)
        labels_path = directory / "soft_labels.json" if directory.is_dir() else directory
        metadata_path = labels_path.parent / "soft_labels_metadata.json"
        self.labels = json.loads(labels_path.read_text())
        if isinstance(self.labels, list):
            self.labels = {str(i): values for i, values in enumerate(self.labels)}

        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        source_names = [str(name) for name in metadata.get("target_species", [])]
        if not source_names and self.labels:
            first = next(iter(self.labels.values()))
            source_names = [f"class_{i}" for i in range(len(first))]

        output_names = list(classes) + (["no_birds"] if include_no_birds else [])
        output_index = {_normalize(name): i for i, name in enumerate(output_names)}
        self.mapping: list[int | None] = []
        for name in source_names:
            key = _normalize(name)
            if key in output_index:
                self.mapping.append(output_index[key])
            elif include_no_birds and ("bird" in key or "background" in key or "silent" in key):
                self.mapping.append(output_index["no_birds"])
            else:
                self.mapping.append(None)

    def get(self, key: str, hard_label: int, num_classes: int) -> torch.Tensor:
        values = self.labels.get(key)
        if values is None:
            values = self.labels.get(Path(key).name)
        target = torch.zeros(num_classes, dtype=torch.float32)
        if values is None:
            target[hard_label] = 1.0
            return target
        vector = torch.tensor(values, dtype=torch.float32)
        if vector.numel() != len(self.mapping):
            raise ValueError(
                f"Soft label for '{key}' has {vector.numel()} values but metadata lists {len(self.mapping)} classes."
            )
        for source, destination in enumerate(self.mapping):
            if destination is not None:
                target[destination] += vector[source]
        mass = target.sum()
        if mass > 0:
            target = target / mass
        else:
            target[hard_label] = 1.0
        return target


class BirdAudioDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        classes: Iterable[str] | None,
        subset: str,
        sample_rate: int = 32000,
        clip_duration: float = 3.0,
        no_birds_dir: str | Path | None = None,
        soft_labels: str | Path | None = None,
        seed: int = 42,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.subset = subset
        self.sample_rate = sample_rate
        self.clip_duration = clip_duration
        self.seed = seed
        self.augment = augment and subset == "train"

        if classes is None:
            classes = sorted(path.name for path in self.root.iterdir() if path.is_dir() and _audio_files(path))
        self.classes = list(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        items: list[tuple[Path, int]] = []
        for name, label in self.class_to_idx.items():
            files = _audio_files(self.root / name)
            if not files:
                raise FileNotFoundError(f"No audio files found for class '{name}' in {self.root / name}")
            for path in _split_items(files, seed)[subset]:
                items.append((path, label))

        include_no_birds = no_birds_dir is not None and Path(no_birds_dir).exists()
        self.output_classes = self.classes + (["no_birds"] if include_no_birds else [])
        if include_no_birds:
            no_bird_files = _audio_files(Path(no_birds_dir))
            if not no_bird_files:
                raise FileNotFoundError(f"No audio files found in no-birds directory {no_birds_dir}")
            for path in _split_items(no_bird_files, seed)[subset]:
                items.append((path, len(self.classes)))

        self.items = items
        self.soft_store = SoftLabelStore(soft_labels, self.classes, include_no_birds) if soft_labels else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        path, label = self.items[index]
        waveform = load_audio(path, self.sample_rate, self.clip_duration)
        if self.augment:
            generator = torch.Generator().manual_seed(self.seed + index)
            gain = 0.8 + 0.4 * torch.rand(1, generator=generator).item()
            waveform = waveform * gain
        if self.soft_store:
            key = path.relative_to(self.root).as_posix() if self.root in path.parents else path.name
            soft = self.soft_store.get(key, label, len(self.output_classes))
        else:
            soft = torch.nn.functional.one_hot(torch.tensor(label), len(self.output_classes)).float()
        return waveform, label, soft


class SyntheticDataset(Dataset):
    def __init__(
        self,
        num_classes: int,
        subset: str,
        num_samples: int = 64,
        sample_rate: int = 32000,
        clip_duration: float = 3.0,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.n_samples = int(sample_rate * clip_duration)
        self.sample_rate = sample_rate
        self.offset = {"train": 0, "val": 1000, "test": 2000}[subset]
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor]:
        label = (index + self.offset) % self.num_classes
        generator = torch.Generator().manual_seed(self.seed + self.offset + index)
        t = torch.arange(self.n_samples, dtype=torch.float32) / self.sample_rate
        frequency = 180.0 + 140.0 * label
        waveform = 0.25 * torch.sin(2 * math.pi * frequency * t)
        waveform = waveform + 0.02 * torch.randn(self.n_samples, generator=generator)
        soft = torch.nn.functional.one_hot(torch.tensor(label), self.num_classes).float()
        return waveform, label, soft


__all__ = ["BirdAudioDataset", "SyntheticDataset", "SoftLabelStore", "load_audio"]
