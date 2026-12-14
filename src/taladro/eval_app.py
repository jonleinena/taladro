"""Deployed eval app: scores LibreYOLO weights on a COCO split with the frozen eval config.

Phase 0 exposes `Evaluator.score`, used for baselines, the GPU cost benchmark and the
determinism check. Phase 1 adds `eval_dev` (edit replay + budget meter) on top of the same
scoring path, so the numbers measured here are the numbers agents will see.

The GPU type is a per-call option (`Evaluator.with_options(gpu=...)`), restricted to
config.EVAL_GPUS by the caller.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import modal

from taladro import config
from taladro.images import gpu_image

app = modal.App(config.EVAL_APP)

coco_volume = modal.Volume.from_name(config.COCO_VOLUME, version=2)
weights_volume = modal.Volume.from_name(config.WEIGHTS_VOLUME, version=2)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalars(results: dict) -> dict:
    return {k: float(v) for k, v in results.items() if isinstance(v, (int, float))}


@app.cls(
    image=gpu_image(),
    gpu=config.EVAL_GPUS[0],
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

    def base_weights(self, model_key: str) -> Path:
        """Base checkpoint on the weights Volume, downloaded from LibreYOLO's HF repo once."""
        spec = config.MODELS[model_key]
        path = Path(config.WEIGHTS_MOUNT) / "base" / spec.weight_file
        if not path.exists():
            from libreyolo.utils.download import download_weights

            weights_volume.reload()
            if not path.exists():
                download_weights(str(path), spec.size)
                weights_volume.commit()
        return path

    @modal.method()
    def score(
        self,
        model_key: str,
        split: str = "smoke",
        batch: int = 32,
        workers: int = 4,
        faster_coco_eval: bool = True,
        repeats: int = 1,
    ) -> dict:
        """Score base weights `repeats` times in this container (determinism, warm timing)."""
        import torch
        from libreyolo import LibreYOLO

        call_start = time.time()
        spec = config.MODELS[model_key]
        weights = self.base_weights(model_key)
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
            "torch": torch.__version__,
            "timing": {
                "container_age_at_call_s": call_start - self.started,
                "load_s": load_s,
                "call_s": time.time() - call_start,
            },
        }
