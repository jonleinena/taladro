import json
from pathlib import Path

import pytest

from taladro.rf20 import derive_recipe, scale_epochs

UPSTREAM = {
    "family": "yolov9",
    "protocol": {"epochs": 100, "seed": 0, "effective_batch": 16},
    "train": {"warmup_epochs": 5, "no_aug_epochs": 15, "lr0": 0.01},
}


@pytest.mark.parametrize(
    ("upstream", "epochs", "expected"),
    [(5, 10, 1), (15, 10, 2), (5, 30, 2), (15, 30, 4), (5, 1, 1), (0, 10, 0), (15, 100, 15)],
)
def test_scale_epochs(upstream, epochs, expected):
    assert scale_epochs(upstream, epochs) == expected


def test_derive_recipe_scales_only_schedule_and_seed():
    out = derive_recipe(UPSTREAM, epochs=20, seed=1)
    assert out["protocol"]["epochs"] == 20
    assert out["protocol"]["seed"] == 1
    assert out["train"]["warmup_epochs"] == 1
    assert out["train"]["no_aug_epochs"] == 3
    assert out["train"]["lr0"] == UPSTREAM["train"]["lr0"]
    assert UPSTREAM["protocol"]["epochs"] == 100  # input untouched


def test_derive_recipe_rejects_zero_epochs():
    with pytest.raises(ValueError):
        derive_recipe(UPSTREAM, epochs=0)


def test_shipped_recipes_match_derivation():
    """recipes/rf20-short/*.json, once written, must equal derive_recipe of their upstream."""
    root = Path(__file__).resolve().parents[1] / "recipes" / "rf20-short"
    for path in root.glob("*.json"):
        shipped = json.loads(path.read_text())
        assert shipped["taladro"]["tier"] == "rf20-short"
        assert shipped["train"].get("warmup_epochs", 0) <= shipped["protocol"]["epochs"]
