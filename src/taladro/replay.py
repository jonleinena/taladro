"""Apply one agent edit to a LibreYOLO model under the no-backprop rules (SPEC section 4).

An edit is a Python file that defines

    def edit(model: torch.nn.Module, ctx: EditContext) -> None

and changes `model` (the LibreYOLO wrapper's `.model`) in place. It runs with gradients disabled and
with `backward` / `autograd.grad` patched to raise. The child must keep every state_dict key and
shape of its parent (value edits only, so the +5% size cap holds trivially). Weights are identified
by a hash over the state_dict tensors, independent of checkpoint metadata.

Runs inside Modal containers (eval) and inside agent sandboxes (the agent may load weights on CPU to
read them). Imports torch lazily so the local CLI does not need it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import random
import types
from dataclasses import dataclass, field
from pathlib import Path

from taladro import config

BLOBS_DIR = Path(config.WEIGHTS_MOUNT) / "blobs"
CALIB_JSON = Path(config.COCO_MOUNT) / "splits" / "calib.json"
CALIB_IMAGES = Path(config.COCO_MOUNT) / "train2017"
BASE = "base"


class RuleViolation(RuntimeError):
    """An edit broke a rule (backprop, shape change, missing `edit`)."""


def state_hash(state_dict) -> str:
    """sha256 over sorted (key, dtype, shape, bytes): same tensors give the same id."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key]
        if not isinstance(tensor, torch.Tensor):
            continue
        t = tensor.detach().cpu().contiguous().reshape(-1)  # 0-dim tensors cannot be viewed
        digest.update(key.encode())
        digest.update(str(t.dtype).encode())
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return digest.hexdigest()


def blob_path(weights_id: str) -> Path:
    return BLOBS_DIR / f"{weights_id}.pt"


@dataclass
class EditContext:
    """What an edit may use besides the model. Calib only: never dev or sealed."""

    wrapper: object  # the LibreYOLO wrapper (preprocess helpers, predict, names)
    device: str
    seed: int = 0
    _calib_ids: list[int] | None = field(default=None, repr=False)

    def calib_image_paths(self, n: int, seed: int | None = None) -> list[Path]:
        """`n` calib image paths, a deterministic sample (seeded) of train2017 minus dev."""
        if self._calib_ids is None:
            data = json.loads(CALIB_JSON.read_text())
            self._calib_ids = sorted(img["file_name"] for img in data["images"])
        rng = random.Random(self.seed if seed is None else seed)
        names = rng.sample(self._calib_ids, min(n, len(self._calib_ids)))
        return [CALIB_IMAGES / name for name in names]

    def calib_annotations_path(self) -> Path:
        """COCO-format labels for the calib pool (train2017 minus dev)."""
        return CALIB_JSON


def _raise(*_args, **_kwargs):
    raise RuleViolation("backprop is not allowed in an edit (SPEC section 4)")


@contextlib.contextmanager
def no_backprop():
    """Disable grad and make every backward entry point raise for the duration of the edit."""
    import torch

    saved = (torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad)
    torch.Tensor.backward = _raise
    torch.autograd.backward = _raise
    torch.autograd.grad = _raise
    try:
        with torch.no_grad():
            yield
    finally:
        torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad = saved


def load_edit(source: str, name: str = "edit"):
    module = types.ModuleType(f"taladro_edit_{name}")
    module.__file__ = f"<edit {name}>"
    exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102 - the edit is the point
    fn = getattr(module, "edit", None)
    if not callable(fn):
        raise RuleViolation("edit file must define `edit(model, ctx)`")
    return fn


def _shape_map(state_dict) -> dict[str, tuple]:
    return {k: tuple(v.shape) for k, v in state_dict.items() if hasattr(v, "shape")}


def apply_edit(wrapper, source: str, name: str, device: str, seed: int = 0) -> None:
    """Run the edit on `wrapper.model` in place, with the rules enforced."""
    import numpy as np
    import torch

    fn = load_edit(source, name)
    before = _shape_map(wrapper.model.state_dict())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    wrapper.model.eval()
    with no_backprop():
        fn(wrapper.model, EditContext(wrapper=wrapper, device=device, seed=seed))
    after = _shape_map(wrapper.model.state_dict())
    if before != after:
        changed = sorted(set(before.items()) ^ set(after.items()))[:5]
        raise RuleViolation(f"edit changed state_dict keys or shapes (value edits only): {changed}")
    for key, value in wrapper.model.state_dict().items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuleViolation(f"edit produced non-finite values in {key}")


def load(model_key: str, weights_id: str, device: str = "cpu"):
    """LibreYOLO wrapper for `base` or a stored child blob."""
    from libreyolo import LibreYOLO

    spec = config.MODELS[model_key]
    if weights_id == BASE:
        path = Path(config.WEIGHTS_MOUNT) / "base" / spec.weight_file
    else:
        path = blob_path(weights_id)
    if not path.exists():
        raise FileNotFoundError(f"weights {weights_id} not found at {path}")
    return LibreYOLO(str(path), size=spec.size, device=device)
