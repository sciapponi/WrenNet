from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _triangular_filterbank(
    centers_hz: torch.Tensor,
    sample_rate: float,
    n_fft: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    bins = torch.arange(n_fft // 2 + 1, device=centers_hz.device, dtype=torch.float32)
    scale = (n_fft / 2.0) / (sample_rate / 2.0)
    lowest = 1.0
    highest = float(n_fft // 2 - 2)
    centers = (centers_hz * scale).clamp(lowest, highest)
    left_bin = min(max(f_min * scale, lowest), highest)
    right_bin = min(max(f_max * scale, lowest), highest)
    left = torch.cat((torch.tensor([left_bin], device=centers.device), centers[:-1]))
    right = torch.cat((centers[1:], torch.tensor([right_bin], device=centers.device)))
    up = (bins.unsqueeze(0) - left.unsqueeze(1)) / (centers.unsqueeze(1) - left.unsqueeze(1) + 1e-8)
    down = (right.unsqueeze(1) - bins.unsqueeze(0)) / (right.unsqueeze(1) - centers.unsqueeze(1) + 1e-8)
    return torch.clamp(torch.minimum(up, down), min=0.0)


class MelFilterBank(nn.Module):
    def __init__(self, sample_rate: int, n_fft: int, n_filters: int, f_min: float, f_max: float) -> None:
        super().__init__()
        points = _mel_to_hz(torch.linspace(_hz_to_mel(torch.tensor(f_min)), _hz_to_mel(torch.tensor(f_max)), n_filters + 2))
        self.register_buffer("bank", _triangular_filterbank(points[1:-1], sample_rate, n_fft, f_min, f_max))

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        return torch.matmul(self.bank.to(power.device), power)


class LinearFilterBank(nn.Module):
    def __init__(self, sample_rate: int, n_fft: int, n_filters: int, f_min: float, f_max: float) -> None:
        super().__init__()
        points = torch.linspace(f_min, f_max, n_filters)
        self.register_buffer("bank", _triangular_filterbank(points, sample_rate, n_fft, f_min, f_max))

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        return torch.matmul(self.bank.to(power.device), power)


class SemiLearnableFilterBank(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        n_filters: int,
        f_min: float,
        f_max: float,
        breakpoint: float,
        transition_width: float,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.n_filters = n_filters
        self.f_min = f_min
        self.f_max = f_max
        self.breakpoint = nn.Parameter(torch.tensor(float(breakpoint)))
        self.transition_width = nn.Parameter(torch.tensor(float(transition_width)))

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        x = torch.linspace(0.0, 1.0, self.n_filters, device=power.device)
        log_part = self.f_min * (self.f_max / self.f_min) ** x
        linear_part = self.f_min + x * (self.f_max - self.f_min)
        position = (self.breakpoint - self.f_min) / (self.f_max - self.f_min)
        width = F.softplus(self.transition_width)
        switch = torch.sigmoid((x - position) * width)
        centers = torch.clamp((1.0 - switch) * log_part + switch * linear_part, self.f_min, self.f_max)
        bank = _triangular_filterbank(centers, self.sample_rate, self.n_fft, self.f_min, self.f_max)
        return torch.matmul(bank, power)


class FullyLearnableFilterBank(nn.Module):
    def __init__(self, sample_rate: int, n_fft: int, n_filters: int, f_min: float, f_max: float) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.f_min = f_min
        self.f_max = f_max
        self.centers = nn.Parameter(torch.linspace(f_min, f_max, n_filters))

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        centers = self.centers.clamp(self.f_min, self.f_max)
        bank = _triangular_filterbank(centers, self.sample_rate, self.n_fft, self.f_min, self.f_max)
        return torch.matmul(bank, power)


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=self.pad,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y[..., :-self.pad] if self.pad else y


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class SeparableBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.main = nn.Sequential(
            CausalConv1d(channels, channels, kernel_size, dilation, groups=channels),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 1),
            nn.BatchNorm1d(channels),
        )
        self.se = SqueezeExcite(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.relu(self.se(self.main(x)) + x))


class MatchboxEncoder(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    SeparableBlock(channels, kernel_size, 1, dropout),
                    SeparableBlock(channels, kernel_size, 2, dropout),
                )
                for _ in range(3)
            ]
        )
        self.skips = nn.ModuleList([nn.Conv1d(channels, channels, 1) for _ in range(3)])
        self.mix = nn.Sequential(nn.Conv1d(channels * 3, channels, 1), nn.BatchNorm1d(channels), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        outputs = []
        for stage, skip in zip(self.stages, self.skips):
            residual = stage(residual)
            outputs.append(F.relu(skip(residual) + x))
        return self.mix(torch.cat(outputs, dim=1))


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.score(x), dim=1)
        return torch.sum(weights * x, dim=1)


class WrenNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        frontend: str = "mel",
        sample_rate: int = 32000,
        n_fft: int = 512,
        hop_length: int = 320,
        n_filters: int = 64,
        f_min: float = 150.0,
        f_max: float = 16000.0,
        breakpoint: float = 8000.0,
        transition_width: float = 200.0,
        base_filters: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if frontend not in {"mel", "linear", "semi", "fully"}:
            raise ValueError(f"Unknown frontend: {frontend}. Choose 'mel', 'linear', 'semi', or 'fully'.")
        self.frontend_name = frontend
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max

        if frontend == "mel":
            self.frontend = MelFilterBank(sample_rate, n_fft, n_filters, f_min, f_max)
        elif frontend == "linear":
            self.frontend = LinearFilterBank(sample_rate, n_fft, n_filters, f_min, f_max)
        elif frontend == "semi":
            self.frontend = SemiLearnableFilterBank(
                sample_rate, n_fft, n_filters, f_min, f_max, breakpoint, transition_width
            )
        else:
            self.frontend = FullyLearnableFilterBank(sample_rate, n_fft, n_filters, f_min, f_max)

        self.initial = nn.Sequential(
            CausalConv1d(n_filters, base_filters, 5),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.encoder = MatchboxEncoder(base_filters, 3, dropout)
        self.final = nn.Sequential(
            CausalConv1d(base_filters, base_filters, 5, dilation=2),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(base_filters, hidden_dim, batch_first=True)
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.attention = AttentionPool(hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.dim() != 3 or waveform.size(1) != 1:
            raise ValueError(f"Expected waveform [batch, time] or [batch, 1, time], got {tuple(waveform.shape)}")
        waveform = waveform.squeeze(1).float()
        window = torch.hann_window(self.n_fft, device=waveform.device)
        stft = torch.stft(waveform, self.n_fft, self.hop_length, window=window, return_complex=True)
        power = stft.real.square() + stft.imag.square()
        features = self.frontend(power)
        features = 10.0 * torch.log10(features + 1e-10)
        features = (features - features.mean(dim=(1, 2), keepdim=True)) / (
            features.std(dim=(1, 2), keepdim=True) + 1e-5
        )
        x = self.initial(features)
        x = self.encoder(x)
        x = self.final(x)
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        x = self.projection(x)
        x = self.attention(x)
        return self.fc(x)


__all__ = [
    "WrenNet",
    "MelFilterBank",
    "LinearFilterBank",
    "SemiLearnableFilterBank",
    "FullyLearnableFilterBank",
]
