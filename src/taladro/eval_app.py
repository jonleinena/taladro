"""Deployed eval app: scores LibreYOLO weights on a COCO split with the frozen eval config.

Phase 0 exposes `Evaluator.score`, used for baselines, the GPU cost benchmark and the
determinism check. Phase 1 adds `eval_dev` (edit replay + budget meter) on top of the same
scoring path, so the numbers measured here are the numbers agents will see.

The GPU type is a per-call option (`Evaluator.with_options(gpu=...)`), restricted to
config.EVAL_GPUS by the caller.
"""

from __future__ import annotations

import time

import modal

from taladro import config
from taladro.images import gpu_image
from taladro.weights import ensure_base, sha256_file

app = modal.App(config.EVAL_APP)

coco_volume = modal.Volume.from_name(config.COCO_VOLUME, version=2)
weights_volume = modal.Volume.from_name(config.WEIGHTS_VOLUME, version=2)


def _scalars(results: dict) -> dict:
    """Plain-float metrics (numpy / torch scalars converted) so results unpickle without torch."""
    import numbers

    out = {}
    for key, value in results.items():
        if isinstance(value, numbers.Number) or getattr(value, "ndim", None) == 0:
            out[str(key)] = float(value)
    return out


@app.cls(
    image=gpu_image(),
    gpu=config.EVAL_GPU,
    cpu=config.EVAL_CPU,
    memory=config.EVAL_MEMORY_MIB,
    volumes={config.COCO_MOUNT: coco_volume, config.WEIGHTS_MOUNT: weights_volume},
    timeout=3600,
    scaledown_window=60,
)
class Evaluator:
    @modal.enter()
    def start(self) -> None:
        self.started = time.time()

    @modal.method()
    def score(
        self,
        model_key: str,
        split: str = "smoke",
        batch: int = 32,
        workers: int = 4,
        faster_coco_eval: bool = True,
        repeats: int = 1,
    ) -> str:
        """Score base weights `repeats` times in this container (determinism, warm timing).

        Returns JSON text, never Python objects: callers do not have torch installed, and any
        torch/numpy object in a pickled result (or exception) would fail to unpickle there.
        Remote errors come back as {"error": <traceback>}.
        """
        import json
        import traceback

        try:
            result = self._score(model_key, split, batch, workers, faster_coco_eval, repeats)
        except Exception:
            result = {"error": traceback.format_exc()}
        return json.dumps(result, default=str)

    def _score(
        self,
        model_key: str,
        split: str,
        batch: int,
        workers: int,
        faster_coco_eval: bool,
        repeats: int,
    ) -> dict:
        import torch
        from libreyolo import LibreYOLO

        call_start = time.time()
        spec = config.MODELS[model_key]
        weights = ensure_base(model_key, weights_volume)
        t0 = time.time()
        model = LibreYOLO(model_path=str(weights), size=spec.size, device="cuda")
        load_s = time.time() - t0

        runs = []
        for _ in range(repeats):
            t0 = time.time()
            results = model.val(
                data=f"{config.COCO_MOUNT}/splits/{split}.yaml",
                batch=batch,
                imgsz=spec.imgsz,
                conf=config.EVAL_CONF,
                iou=config.EVAL_IOU,
                max_det=config.EVAL_MAX_DET,
                workers=workers,
                verbose=False,
                faster_coco_eval=faster_coco_eval,
            )
            runs.append({"metrics": _scalars(results), "val_s": time.time() - t0})
        return {
            "model": model_key,
            "split": split,
            "weights_sha256": sha256_file(weights),
            "batch": batch,
            "workers": workers,
            "faster_coco_eval": faster_coco_eval,
            "runs": runs,
            "gpu_name": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "timing": {
                "container_age_at_call_s": call_start - self.started,
                "load_s": load_s,
                "call_s": time.time() - call_start,
            },
        }
