import types

import pytest
import torch

from taladro import replay


def _wrapper():
    torch.manual_seed(0)
    return types.SimpleNamespace(model=torch.nn.Sequential(torch.nn.Linear(4, 3)))


def test_value_edit_changes_hash():
    w = _wrapper()
    before = replay.state_hash(w.model.state_dict())
    replay.apply_edit(w, "def edit(model, ctx):\n    model[0].bias.add_(1.0)\n", "bias", "cpu")
    assert replay.state_hash(w.model.state_dict()) != before


def test_hash_is_stable():
    a, b = _wrapper(), _wrapper()
    assert replay.state_hash(a.model.state_dict()) == replay.state_hash(b.model.state_dict())


@pytest.mark.parametrize(
    "source",
    [
        "def edit(model, ctx):\n    model[0].weight.sum().backward()\n",
        "import torch\ndef edit(model, ctx):\n    torch.autograd.grad(model[0].weight.sum(), [model[0].weight])\n",
    ],
)
def test_backprop_is_refused(source):
    w = _wrapper()
    with pytest.raises((replay.RuleViolation, RuntimeError)):
        replay.apply_edit(w, source, "bp", "cpu")
    # guards are restored afterwards
    x = torch.ones(2, requires_grad=True)
    x.sum().backward()
    assert x.grad is not None


def test_requires_grad_inside_edit_still_cannot_backprop():
    source = (
        "import torch\n"
        "def edit(model, ctx):\n"
        "    with torch.enable_grad():\n"
        "        model[0].weight.sum().backward()\n"
    )
    with pytest.raises(replay.RuleViolation):
        replay.apply_edit(_wrapper(), source, "bp", "cpu")


def test_shape_change_is_refused():
    source = "import torch\ndef edit(model, ctx):\n    model[0].bias = torch.nn.Parameter(torch.zeros(5))\n"
    with pytest.raises(replay.RuleViolation, match="shapes"):
        replay.apply_edit(_wrapper(), source, "shape", "cpu")


def test_non_finite_is_refused():
    source = "def edit(model, ctx):\n    model[0].bias.fill_(float('nan'))\n"
    with pytest.raises(replay.RuleViolation, match="non-finite"):
        replay.apply_edit(_wrapper(), source, "nan", "cpu")


def test_missing_edit_function():
    with pytest.raises(replay.RuleViolation, match="define"):
        replay.apply_edit(_wrapper(), "x = 1\n", "none", "cpu")


def test_hash_handles_zero_dim_long():
    sd = {"n": torch.tensor(5), "w": torch.ones(2)}
    assert replay.state_hash(sd) != replay.state_hash({"n": torch.tensor(6), "w": torch.ones(2)})
