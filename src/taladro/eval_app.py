"""Deployed eval app: scores LibreYOLO weights on a COCO split with the frozen eval config.

`Evaluator.score` (Phase 0) scores base weights: baselines, the GPU cost benchmark and the
determinism check. `Evaluator.eval_dev` (Phase 1) is what agents call: it loads the parent weights
by id, applies one edit under the no-backprop rules, stores the child by id, scores dev and charges
the run's GPU-USD budget. Both use the same `_val`, so the numbers agree.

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
runs_dict = modal.Dict.from_name(config.RUNS_DICT, create_if_missing=True)  # run -> caps
spend_dict = modal.Dict.from_name(config.SPEND_DICT, create_if_missing=True)  # run -> USD
scores_dict = modal.Dict.from_name(config.SCORES_DICT, create_if_missing=True)  # key -> metrics
EVAL_SPLITS = ("smoke", "dev")  # eval_dev never scores sealed


def _scalars(results: dict) -> dict:
    """Plain-float metrics (numpy / torch scalars converted) so results unpickle without torch."""
    import numbers

    out = {}
    for key, value in results.items():
        if isinstance(value, numbers.Number) or getattr(value, "ndim", None) == 0:
            out[str(key)] = float(value)
    return out


def _val(model, spec, split, batch=32, workers=4, faster_coco_eval=True) -> dict:
    """The frozen eval config (SPEC section 4) on one split."""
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
    return _scalars(results)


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
            metrics = _val(model, spec, split, batch, workers, faster_coco_eval)
            runs.append({"metrics": metrics, "val_s": time.time() - t0})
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

    @modal.method()
    def eval_dev(
        self,
        run: str,
        agent: str,
        parent: str,
        source: str | None = None,
        name: str = "edit",
        split: str = "dev",
    ) -> str:
        """Apply `source` (an edit file's text) to `parent` and score the child on `split`.

        `parent` is "base" or a weights id. With no `source`, scores the parent itself. Returns JSON
        text: {"error": ...} on a refused call, a rule violation or a crash.
        """
        import json
        import traceback

        call_start = time.time()
        try:
            result = self._eval_dev(run, agent, parent, source, name, split, call_start)
        except Exception as exc:
            result = {"error": traceback.format_exc(), "error_type": type(exc).__name__}
            self._charge(run, call_start, result)
        return json.dumps(result, default=str)

    def _charge(self, run: str, call_start: float, result: dict) -> None:
        """Add this call's GPU-USD to the run's meter (not atomic: concurrent calls may race)."""
        usd = (time.time() - call_start) * config.usd_per_sec(
            config.EVAL_GPU, config.EVAL_CPU, config.EVAL_MEMORY_MIB
        )
        spent = spend_dict.get(run, 0.0) + usd
        spend_dict[run] = spent
        result["usd"] = usd
        result["run_spent_usd"] = spent

    def _eval_dev(self, run, agent, parent, source, name, split, call_start) -> dict:
        import json

        from taladro import replay

        caps = runs_dict.get(run)
        if caps is None:
            return {"error": f"unknown run {run!r}: launch it first", "error_type": "Refused"}
        if split not in EVAL_SPLITS:
            return {"error": f"split must be one of {EVAL_SPLITS}", "error_type": "Refused"}
        spent = spend_dict.get(run, 0.0)
        if spent >= caps["usd_cap"]:
            return {
                "error": f"run budget exhausted: {spent:.2f} of {caps['usd_cap']:.2f} USD",
                "error_type": "BudgetExhausted",
            }
        model_key = caps["model"]
        spec = config.MODELS[model_key]
        ensure_base(model_key, weights_volume)
        weights_volume.reload()

        t0 = time.time()
        wrapper = replay.load(model_key, parent, device="cuda")
        child, edit_s = parent, 0.0
        if source is not None:
            replay.apply_edit(wrapper, source, name, device="cuda")
            edit_s = time.time() - t0
            child = replay.state_hash(wrapper.model.state_dict())
            blob = replay.blob_path(child)
            if not blob.exists():
                blob.parent.mkdir(parents=True, exist_ok=True)
                tmp = blob.with_suffix(".tmp")
                wrapper.save(str(tmp))
                tmp.rename(blob)
                weights_volume.commit()
            wrapper = replay.load(model_key, child, device="cuda")  # score what was stored
            if replay.state_hash(wrapper.model.state_dict()) != child:
                raise RuntimeError("stored child does not round-trip to the same weights")

        key = f"{model_key}:{split}:{config.EVAL_GPU}:{child}"
        metrics = scores_dict.get(key)
        cached = metrics is not None
        t1 = time.time()
        if not cached:
            metrics = _val(wrapper, spec, split)
            scores_dict[key] = metrics
        val_s = time.time() - t1
        parent_metrics = scores_dict.get(f"{model_key}:{split}:{config.EVAL_GPU}:{parent}")

        result = {
            "run": run,
            "agent": agent,
            "model": model_key,
            "split": split,
            "gpu": config.EVAL_GPU,
            "parent": parent,
            "child": child,
            "name": name,
            "mAP": metrics["metrics/mAP50-95"],
            "mAP50": metrics.get("metrics/mAP50"),
            "parent_mAP": parent_metrics["metrics/mAP50-95"] if parent_metrics else None,
            "cached_score": cached,
            "edit_s": edit_s,
            "val_s": val_s,
            "metrics": metrics,
        }
        self._charge(run, call_start, result)
        result["usd_cap"] = caps["usd_cap"]
        log = replay.BLOBS_DIR.parent / "log" / run
        log.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        entry = dict(result, source=source, time=stamp)
        (log / f"{stamp}_{agent}_{child[:12]}.json").write_text(json.dumps(entry, indent=1))
        weights_volume.commit()
        return result
