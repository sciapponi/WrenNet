import torch

from wrennet.train import focal_cross_entropy


def test_focal_loss_is_positive_and_downweights_confident_examples() -> None:
    weights = torch.ones(2)
    labels = torch.tensor([0, 1])
    uncertain = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    confident = torch.tensor([[3.0, -3.0], [-3.0, 3.0]])
    uncertain_loss = focal_cross_entropy(uncertain, labels, weights, gamma=2.0)
    confident_loss = focal_cross_entropy(confident, labels, weights, gamma=2.0)
    assert torch.isfinite(uncertain_loss) and uncertain_loss.item() > 0.0
    assert confident_loss < uncertain_loss
