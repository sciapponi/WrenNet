from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import BirdAudioDataset, SyntheticDataset
from .model import WrenNet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train WrenNet on selected bird classes")
    parser.add_argument("--mode", choices=["supervised", "distill"], default="supervised")
    parser.add_argument("--frontend", choices=["mel", "linear", "semi", "fully"], default="mel")
    parser.add_argument("--classes", nargs="+", default=None, help="Class folder names, in label-index order")
    parser.add_argument("--data-dir", type=Path, default=Path("data/bird_sound_dataset"))
    parser.add_argument("--no-birds-dir", type=Path, default=None)
    parser.add_argument("--soft-labels", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Use random audio instead of dataset files")
    parser.add_argument("--smoke-classes", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--filter-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--sample-rate", type=int, default=32000)
    parser.add_argument("--clip-duration", type=float, default=3.0)
    parser.add_argument("--n-fft", type=int, default=512)
    parser.add_argument("--hop-length", type=int, default=320)
    parser.add_argument("--n-filters", type=int, default=64)
    parser.add_argument("--f-min", type=float, default=150.0)
    parser.add_argument("--f-max", type=float, default=16000.0)
    parser.add_argument("--breakpoint", type=float, default=8000.0)
    parser.add_argument("--transition-width", type=float, default=200.0)
    parser.add_argument("--base-filters", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_loaders(args: argparse.Namespace) -> tuple[list[DataLoader], DataLoader, list[str], torch.Tensor]:
    if args.smoke:
        num_classes = args.smoke_classes
        classes = [f"class_{i}" for i in range(num_classes)]
        makers = lambda subset: SyntheticDataset(
            num_classes,
            subset,
            num_samples=32,
            sample_rate=args.sample_rate,
            clip_duration=args.clip_duration,
            seed=args.seed,
        )
    else:
        classes = list(args.classes) if args.classes else sorted(
            path.name for path in args.data_dir.iterdir() if path.is_dir()
        )
        if not classes:
            raise ValueError(f"No classes found in {args.data_dir}. Pass --classes or check --data-dir.")
        makers = lambda subset: BirdAudioDataset(
            root=args.data_dir,
            classes=classes,
            subset=subset,
            sample_rate=args.sample_rate,
            clip_duration=args.clip_duration,
            no_birds_dir=args.no_birds_dir,
            soft_labels=args.soft_labels,
            seed=args.seed,
            augment=subset == "train",
        )

    if args.mode == "distill" and not args.smoke and args.soft_labels is None:
        raise ValueError("--soft-labels is required for distillation")

    train_set = makers("train")
    val_set = makers("val")
    test_set = makers("test")
    output_classes = list(getattr(train_set, "output_classes", classes))
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    if hasattr(train_set, "items"):
        counts = torch.bincount(
            torch.tensor([label for _, label in train_set.items]), minlength=len(output_classes)
        ).float()
    else:
        counts = torch.full((len(output_classes),), float(len(train_set)))
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (len(counts) * counts)

    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return [train_loader, val_loader], test_loader, output_classes, weights


def build_model(args: argparse.Namespace, num_classes: int) -> WrenNet:
    return WrenNet(
        num_classes=num_classes,
        frontend=args.frontend,
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_filters=args.n_filters,
        f_min=args.f_min,
        f_max=args.f_max,
        breakpoint=args.breakpoint,
        transition_width=args.transition_width,
        base_filters=args.base_filters,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )


def build_optimizer(model: WrenNet, args: argparse.Namespace) -> torch.optim.Optimizer:
    main: list[torch.nn.Parameter] = []
    breakpoint: list[torch.nn.Parameter] = []
    transition: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if "frontend.breakpoint" in name:
            breakpoint.append(parameter)
        elif "frontend.transition_width" in name:
            transition.append(parameter)
        else:
            main.append(parameter)
    breakpoint_lr = args.filter_lr if args.filter_lr is not None else args.lr * 15.0
    transition_lr = args.filter_lr if args.filter_lr is not None else args.lr * 5.0
    groups = [{"params": main, "lr": args.lr}]
    if breakpoint:
        groups.append({"params": breakpoint, "lr": breakpoint_lr})
    if transition:
        groups.append({"params": transition, "lr": transition_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def focal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    cross_entropy = -log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    probability = (-cross_entropy).exp().clamp(min=1e-6, max=1.0)
    return (weights[labels] * (1.0 - probability).pow(gamma) * cross_entropy).mean()


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    soft: torch.Tensor,
    args: argparse.Namespace,
    weights: torch.Tensor,
) -> torch.Tensor:
    hard = focal_cross_entropy(logits, labels, weights, args.gamma)
    if args.mode == "supervised":
        return hard
    student = F.log_softmax(logits / args.temperature, dim=1)
    teacher = F.softmax(soft / args.temperature, dim=1)
    distill = F.kl_div(student, teacher, reduction="batchmean") * args.temperature**2
    return (1.0 - args.alpha) * hard + args.alpha * distill


def run_epoch(
    model: WrenNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for waveform, labels, soft in loader:
            waveform = waveform.to(device, non_blocking=True)
            labels = torch.as_tensor(labels, device=device, dtype=torch.long)
            soft = soft.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(waveform)
            loss = compute_loss(logits, labels, soft, args, weights)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def json_ready(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.n_fft % 2:
        raise ValueError("--n-fft must be even")
    if args.hop_length <= 0:
        raise ValueError("--hop-length must be positive")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1")
    if args.gamma < 0.0:
        raise ValueError("--gamma must be non-negative")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    (train_loader, val_loader), test_loader, classes, weights = build_loaders(args)
    weights = weights.to(device)
    num_classes = len(classes)
    model = build_model(args, num_classes).to(device)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    run_name = f"{args.mode}_{args.frontend}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = args.out or Path("runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    config = json_ready(vars(args))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    print(f"mode={args.mode} frontend={args.frontend} classes={num_classes} device={device}")
    print(f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)}")
    print(f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, device, weights, args)
        val_loss, val_acc = run_epoch(model, val_loader, None, device, weights, args)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} "
            f"time={time.time() - started:.1f}s"
        )

    test_loss, test_acc = run_epoch(model, test_loader, None, device, weights, args)
    print(f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "config": config,
            "test_acc": test_acc,
        },
        out_dir / "model.pt",
    )
    print(f"saved {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
