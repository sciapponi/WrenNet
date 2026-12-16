"""Turn BirdNET confidences into a distillation target.

BirdNET outputs independent per-species confidences in [0, 1] (sigmoid, not a
softmax). They are *not* logits, so ``softmax(conf / T)`` collapses to an almost
uniform target (e.g. [0.9, 0.05, 0.05] at T=3 -> [0.40, 0.30, 0.30]), which turns
distillation into label smoothing.

Instead:
  1. background mass = prod_i (1 - c_i)   (probability that no species is present);
  2. p = [c_1, ..., c_K, background] / sum           (a proper distribution);
  3. temperature softening q = p^(1/T) / sum = softmax(log p / T).

Rows with no teacher information (all zeros, e.g. files without soft labels)
are flagged so the KL term can skip them.
"""
from __future__ import annotations

import torch

EPS = 1e-8


def birdnet_teacher_distribution(
    confidences: torch.Tensor,
    temperature: float = 1.0,
    background_index: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(target, valid)``.

    Args:
        confidences: [B, C] BirdNET confidences; column ``background_index`` is the
            non-bird class and its stored value is ignored (recomputed from species).
        temperature: softening temperature T (>0).
        background_index: index of the non-bird column (default: last).

    Returns:
        target: [B, C] probability distribution per row.
        valid:  [B] bool, False for rows with no teacher information.
    """
    conf = confidences.float().clamp(0.0, 1.0)
    num_classes = conf.size(1)
    bg = background_index % num_classes
    species_mask = torch.ones(num_classes, dtype=torch.bool, device=conf.device)
    species_mask[bg] = False

    species = conf[:, species_mask]
    valid = conf.sum(dim=1) > 0

    background = torch.prod(1.0 - species, dim=1)
    p = conf.clone()
    p[:, bg] = background
    p = p / p.sum(dim=1, keepdim=True).clamp_min(EPS)

    target = torch.softmax(torch.log(p + EPS) / float(temperature), dim=1)
    return target, valid


def masked_kl(student_log_probs: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """KL(target || student) averaged over valid rows (0 if none)."""
    kl = (target * (torch.log(target + EPS) - student_log_probs)).sum(dim=1)
    if valid.any():
        return kl[valid].mean()
    return kl.sum() * 0.0
