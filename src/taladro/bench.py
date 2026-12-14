"""Phase 0 measurements: eval cost per GPU type, determinism, baselines, RF20 fine-tune cost.

Every number written to bench/*.json comes from a run; nothing here is estimated. USD figures are
measured seconds times the Modal list price in config (GPU + reserved CPU + reserved memory).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import modal

from taladro import config

BENCH_DIR = config.REPO_ROOT / "bench"
COSTS = BENCH_DIR / "costs.json"
BASELINES = BENCH_DIR / "baselines.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _merge(path: Path, key: str, value) -> None:
    data = _load(path)
    data[key] = value
    data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _evaluator(gpu: str):
    if gpu not in config.EVAL_GPUS:
        raise ValueError(f"eval GPUs are limited to {config.EVAL_GPUS}")
    return modal.Cls.from_name(config.EVAL_APP, "Evaluator").with_options(gpu=gpu)()


def _eval_rate(gpu: str) -> float:
    return config.usd_per_sec(gpu, config.EVAL_CPU, config.EVAL_MEMORY_MIB)


def summarize_eval(result: dict, gpu: str) -> dict:
    """Timing, cost and determinism summary of one `Evaluator.score` call."""
    maps = [run["metrics"].get("mAP50-95", run["metrics"].get("mAP")) for run in result["runs"]]
    times = [run["val_s"] for run in result["runs"]]
    warm = times[1:] or times
    rate = _eval_rate(gpu)
    return {
        "gpu": gpu,
        "gpu_name": result["gpu_name"],
        "mAP": maps,
        "identical_across_repeats": len(set(maps)) == 1,
        "val_s": times,
        "warm_val_s_mean": statistics.mean(warm),
        "first_call_s": result["timing"]["call_s"] - sum(times[1:]),
        "container_age_at_call_s": result["timing"]["container_age_at_call_s"],
        "usd_per_sec": rate,
        "usd_per_eval_warm": statistics.mean(warm) * rate,
        "metrics": result["runs"][0]["metrics"],
        "weights_sha256": result["weights_sha256"],
        "batch": result["batch"],
        "faster_coco_eval": result["faster_coco_eval"],
    }


def run_grid(models: list[str], gpus: list[str], split: str, repeats: int) -> dict:
    """One container per (model, gpu), all in parallel; `repeats` evals inside each."""
    calls = {
        (m, g): _evaluator(g).score.spawn(m, split, repeats=repeats) for m in models for g in gpus
    }
    out: dict = {}
    for (m, g), call in calls.items():
        out.setdefault(m, {})[g] = summarize_eval(call.get(), g)
    return out


def smoke() -> dict:
    grid = run_grid(sorted(config.MODELS), [config.EVAL_GPUS[0]], "smoke", repeats=1)
    print(json.dumps(grid, indent=2))
    return grid


def eval_costs(repeats: int = 3) -> dict:
    grid = run_grid(sorted(config.MODELS), list(config.EVAL_GPUS), "dev", repeats=repeats)
    cheapest = {
        m: min(by_gpu.values(), key=lambda s: s["usd_per_eval_warm"])["gpu"]
        for m, by_gpu in grid.items()
    }
    value = {
        "split": "dev",
        "cpu": config.EVAL_CPU,
        "memory_mib": config.EVAL_MEMORY_MIB,
        "price_source": "https://modal.com/pricing, read 2026-12-14",
        "by_model": grid,
        "cheapest_gpu": cheapest,
    }
    _merge(COSTS, "dev_eval", value)
    print(json.dumps(value, indent=2))
    return value


def baselines(gpu: str) -> dict:
    """dev + sealed (val2017) for both models in fresh containers; compare sealed to published."""
    dev = run_grid(sorted(config.MODELS), [gpu], "dev", repeats=1)
    sealed = run_grid(sorted(config.MODELS), [gpu], "sealed", repeats=1)
    value = {}
    for m, spec in config.MODELS.items():
        s = sealed[m][gpu]
        value[m] = {
            "gpu": gpu,
            "weights_sha256": s["weights_sha256"],
            "dev": dev[m][gpu]["metrics"],
            "dev_mAP": dev[m][gpu]["mAP"][0],
            "sealed": s["metrics"],
            "sealed_mAP": s["mAP"][0],
            "published_val2017_mAP": spec.published_val2017_map,
            "sealed_minus_published": s["mAP"][0] - spec.published_val2017_map,
            "dev_container_age_at_call_s": dev[m][gpu]["container_age_at_call_s"],
            "sealed_eval_s": s["val_s"][0],
        }
    _merge(BASELINES, "coco", value)
    print(json.dumps(value, indent=2))
    return value


def rf20_cost(model_keys: list[str], datasets: list[str], epochs: int = 1) -> dict:
    """Short seed-0 fine-tunes on a few datasets: measured L40S time and USD per fine-tune.

    Rows land in costs.json under rf20_finetune[<model>]["<dataset>@E<epochs>"]. Any projection to
    a full RF20-short sweep is computed from these measured rows only.
    """
    from taladro import rf20

    with modal.enable_output(), rf20.app.run():
        upstream = rf20.fetch_upstream_recipes.remote()
        calls = {}
        for m in model_keys:
            recipe = rf20.derive_recipe(upstream[config.MODELS[m].family], epochs=epochs, seed=0)
            for d in datasets:
                calls[(m, d)] = rf20.finetune.spawn(m, d, recipe)
        rows = {}
        for key, call in calls.items():
            try:
                rows[key] = call.get()
            except Exception as exc:  # keep the other measurements
                rows[key] = {"error": f"{type(exc).__name__}: {exc}"}

    rate = config.usd_per_sec(config.TRAIN_GPU, config.TRAIN_CPU, config.TRAIN_MEMORY_MIB)
    data = _load(COSTS).get("rf20_finetune", {"gpu": config.TRAIN_GPU, "usd_per_sec": rate})
    for (m, d), row in rows.items():
        entry = dict(row)
        if "timing" in row:
            entry["usd"] = row["timing"]["total_s"] * rate
            entry["train_s_per_image_epoch"] = row["timing"]["train_s"] / (
                row["num_train_images"] * row["epochs"]
            )
        data.setdefault(m, {})[f"{d}@E{epochs}"] = entry
    _merge(COSTS, "rf20_finetune", data)
    print(json.dumps(data, indent=2))
    return data
