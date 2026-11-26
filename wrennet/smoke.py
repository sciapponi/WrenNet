from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .train import main as train_main


def smoke(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run short random-data training checks for all frontends")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    combinations = [
        ("supervised", "mel"),
        ("supervised", "linear"),
        ("supervised", "semi"),
        ("supervised", "fully"),
        ("distill", "mel"),
        ("distill", "linear"),
        ("distill", "semi"),
        ("distill", "fully"),
    ]
    with tempfile.TemporaryDirectory(prefix="wrennet_smoke_") as directory:
        for mode, frontend in combinations:
            print(f"\n=== smoke: mode={mode} frontend={frontend} ===")
            train_main(
                [
                    "--smoke",
                    "--mode", mode,
                    "--frontend", frontend,
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--num-workers", "0",
                    "--n-fft", "256",
                    "--hop-length", "128",
                    "--n-filters", "16",
                    "--base-filters", "8",
                    "--hidden-dim", "8",
                    "--smoke-classes", "3",
                    "--out", str(Path(directory) / f"{mode}_{frontend}"),
                ]
            )
    print("\nAll smoke checks passed.")


if __name__ == "__main__":
    smoke()
