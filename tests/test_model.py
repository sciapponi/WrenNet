import torch

from wrennet.model import WrenNet


def make_model(frontend: str) -> WrenNet:
    return WrenNet(
        num_classes=3,
        frontend=frontend,
        sample_rate=8000,
        n_fft=128,
        hop_length=64,
        n_filters=8,
        f_min=100.0,
        f_max=3000.0,
        base_filters=4,
        hidden_dim=6,
    )


def test_forward_shapes() -> None:
    for frontend in ("mel", "linear", "semi", "fully"):
        model = make_model(frontend)
        output = model(torch.randn(2, 8000))
        assert output.shape == (2, 3)
        assert torch.isfinite(output).all()


def test_semi_filterbank_parameters_train() -> None:
    model = make_model("semi")
    breakpoint = dict(model.named_parameters())["frontend.breakpoint"]
    width = dict(model.named_parameters())["frontend.transition_width"]
    output = model(torch.randn(2, 8000))
    output.sum().backward()
    assert breakpoint.grad is not None and torch.isfinite(breakpoint.grad).all()
    assert width.grad is not None and torch.isfinite(width.grad).all()


def test_fully_learnable_filterbank_trains() -> None:
    model = make_model("fully")
    centers = dict(model.named_parameters())["frontend.centers"]
    output = model(torch.randn(2, 8000))
    output.sum().backward()
    assert centers.grad is not None and torch.isfinite(centers.grad).all()


def test_fixed_frontends_have_no_trainable_filter() -> None:
    for frontend in ("mel", "linear"):
        model = make_model(frontend)
        names = dict(model.named_parameters())
        assert "frontend.breakpoint" not in names
        assert "frontend.transition_width" not in names
        assert "frontend.centers" not in names
