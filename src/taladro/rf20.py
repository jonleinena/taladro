"""RF20-short fine-tunes (SPEC section 4b), wrapping va-bench at its pinned commit.

One call = one (model, dataset, seed) fine-tune on config.TRAIN_GPU, followed by one scoring of the
`test` split with the upstream protocol (pycocotools, maxDets=500, conf 0.001, NMS IoU 0.65).
Upstream code is reused for data YAML, batch plan, train kwargs, prediction and COCO eval. The
only departures from upstream are those SPEC 4b names: a derived short recipe (epochs E, scaled
warmup / no-aug epochs, chosen seed) and a starting checkpoint that may be an edited one.

Volume layout (config.RF_MOUNT):
    rf20vl/<dataset>/...                            datasets + versions.json
    runs/<model>/<gpu>/<recipe_sha12>/<weights_sha12>/<dataset>/  best.pt, result.json
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import modal

from taladro import config
from taladro.images import gpu_image
from taladro.weights import ensure_base, sha256_file

app = modal.App("taladro-rf20")

rf_volume = modal.Volume.from_name(config.RF_VOLUME, version=2)
weights_volume = modal.Volume.from_name(config.WEIGHTS_VOLUME, version=2)

TEST_CONF = 0.001
TEST_IOU = 0.65
TEST_MAX_DET = 500
RECIPES_DIR = config.REPO_ROOT / "recipes" / "rf20-short"


def scale_epochs(upstream: int, epochs: int, full: int = 100) -> int:
    """Upstream epoch count scaled by epochs/full, rounded, minimum 1 (0 stays 0)."""
    if upstream == 0:
        return 0
    return max(1, round(upstream * epochs / full))


def derive_recipe(upstream: dict, epochs: int, seed: int = 0) -> dict:
    """RF20-short recipe: upstream recipe with E epochs and scaled warmup / no-aug epochs."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    recipe = copy.deepcopy(upstream)
    full = int(upstream["protocol"]["epochs"])
    recipe["protocol"]["epochs"] = epochs
    recipe["protocol"]["seed"] = seed
    for key in ("warmup_epochs", "no_aug_epochs"):
        if key in recipe["train"]:
            recipe["train"][key] = scale_epochs(int(upstream["train"][key]), epochs, full)
    recipe["taladro"] = {
        "tier": "rf20-short",
        "derived_from": f"va_bench/recipes/rf100vl/{upstream['family']}.json",
        "va_bench_commit": config.VA_BENCH_COMMIT,
        "scaled_keys": ["epochs", "warmup_epochs", "no_aug_epochs"],
    }
    return recipe


def canonical_sha256(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class GpuSampler:
    """Samples `nvidia-smi` once a second in the background: utilization % and memory MiB."""

    def __enter__(self) -> GpuSampler:
        import subprocess

        self.log = Path("/tmp/gpu_samples.csv")
        self.handle = self.log.open("w")
        self.proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=self.handle,
        )
        return self

    def __exit__(self, *exc) -> None:
        self.proc.terminate()
        self.proc.wait()
        self.handle.close()

    def summary(self) -> dict:
        rows = []
        for line in self.log.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                rows.append((int(parts[0]), int(parts[1])))
        if not rows:
            return {"samples": 0}
        util = sorted(r[0] for r in rows)
        return {
            "samples": len(rows),
            "util_mean_pct": sum(util) / len(util),
            "util_median_pct": util[len(util) // 2],
            "util_ge_80_fraction": sum(u >= 80 for u in util) / len(util),
            "mem_max_mib": max(r[1] for r in rows),
        }


def _score_test(model_key: str, checkpoint: Path, dataset_dir: Path) -> dict:
    from va_bench.coco_eval import evaluate_coco
    from va_bench.models import get_spec
    from va_bench.rf100vl import (
        _load_for_dataset,
        _predictions_for_split,
        category_mapping,
        load_dataset_split,
    )

    spec = get_spec(config.MODELS[model_key].key)
    predict, _imgsz, _params, _device = _load_for_dataset(
        spec, "pytorch", checkpoint, "cuda:0", TEST_CONF, TEST_IOU, TEST_MAX_DET
    )
    coco_gt, img_ids, img_dir = load_dataset_split(dataset_dir, "test")
    preds, _times = _predictions_for_split(
        predict, coco_gt, img_ids, img_dir, category_mapping(coco_gt), "test", False
    )
    return evaluate_coco(coco_gt, preds, image_ids=img_ids, max_det=TEST_MAX_DET)


@app.function(
    image=gpu_image(),
    gpu=config.TRAIN_GPU,
    cpu=config.TRAIN_CPU,
    memory=config.TRAIN_MEMORY_MIB,
    volumes={config.RF_MOUNT: rf_volume, config.WEIGHTS_MOUNT: weights_volume},
    timeout=6 * 3600,
)
def finetune(model_key: str, dataset: str, recipe: dict, weights: str = "base") -> dict:
    """Fine-tune `weights` ("base" or a path on the weights Volume) on one RF20 dataset."""
    import torch
    from libreyolo import LibreYOLO
    from va_bench.models import get_spec
    from va_bench.rf100vl_train import (
        build_train_kwargs,
        generate_data_yaml,
        seed_worker_process,
        select_batch_plan,
    )

    t_start = time.time()
    spec = get_spec(config.MODELS[model_key].key)
    weights_path = (
        ensure_base(model_key, weights_volume)
        if weights == "base"
        else Path(config.WEIGHTS_MOUNT) / weights
    )
    weights_sha = sha256_file(weights_path)
    recipe_sha = canonical_sha256(recipe)
    gpu_slug = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace(" ", "-")
    out_dir = (
        Path(config.RF_MOUNT)
        / "runs"
        / model_key
        / gpu_slug
        / recipe_sha[:12]
        / weights_sha[:12]
        / dataset
    )
    if (out_dir / "result.json").exists():
        return json.loads((out_dir / "result.json").read_text())

    # Local copy from one tar: per-file reads from the Volume cost ~11 min of idle L40S on a
    # 1.3k-image dataset (Phase 0), a single sequential read takes seconds.
    local = Path("/tmp/rf") / dataset
    t0 = time.time()
    _extract(dataset, local.parent)
    copy_s = time.time() - t0

    run_dir = Path("/tmp/runs") / dataset
    data_yaml, facts = generate_data_yaml(local, run_dir / "data.yaml")
    batch_plan = select_batch_plan(recipe, spec, facts)
    kwargs = build_train_kwargs(
        recipe, spec, batch_plan, data_yaml=data_yaml, run_dir=run_dir, resume=False
    )
    seed_worker_process(int(recipe["protocol"]["seed"]))
    model = LibreYOLO(model_path=str(weights_path), size=spec.constructor_size, device="cuda:0")
    t0 = time.time()
    with GpuSampler() as gpu_usage:
        train_result = model.train(**kwargs)
    train_s = time.time() - t0
    best = Path(train_result.get("best_checkpoint") or run_dir / "weights" / "best.pt")

    t0 = time.time()
    test = _score_test(model_key, best, local)
    test_s = time.time() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_dir / "best.pt")
    result = {
        "model": model_key,
        "dataset": dataset,
        "weights": weights,
        "weights_sha256": weights_sha,
        "recipe_sha256": recipe_sha,
        "epochs": int(recipe["protocol"]["epochs"]),
        "seed": int(recipe["protocol"]["seed"]),
        "batch_plan": batch_plan,
        "num_train_images": int(facts["num_train_images"]),
        "best_epoch": int(train_result.get("best_epoch", 0)),
        "valid_mAP50_95": float(train_result.get("best_mAP50_95", 0.0)),
        "test": test,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_usage_during_train": gpu_usage.summary(),
        "timing": {
            "copy_s": copy_s,
            "train_s": train_s,
            "test_s": test_s,
            "total_s": time.time() - t_start,
        },
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    rf_volume.commit()
    return result


def upstream_recipe(family: str) -> dict:
    """Read the pinned upstream recipe from the installed va-bench (inside the image)."""
    from va_bench.rf100vl_train import recipe_path_for_family

    return json.loads(Path(recipe_path_for_family(family)).read_text())


def _tar_path(dataset: str, subset: str = "rf20vl") -> Path:
    return Path(config.RF_MOUNT) / f"{subset}-tar" / f"{dataset}.tar"


def _extract(dataset: str, dest: Path, subset: str = "rf20vl") -> None:
    import tarfile

    tar = _tar_path(dataset, subset)
    if not tar.exists():
        raise FileNotFoundError(f"{tar} missing: run `taladro rf20 pack` first")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as handle:
        handle.extractall(dest, filter="data")


@app.function(
    image=gpu_image(), volumes={config.RF_MOUNT: rf_volume}, cpu=2.0, memory=4096, timeout=3 * 3600
)
def pack(subset: str = "rf20vl") -> dict:
    """One uncompressed tar per dataset (CPU-only, once), read by `finetune`. Idempotent."""
    import tarfile

    root = Path(config.RF_MOUNT) / subset
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        tar = _tar_path(d.name, subset)
        if not tar.exists():
            tar.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            tmp = Path("/tmp") / tar.name
            with tarfile.open(tmp, "w") as handle:
                handle.add(d, arcname=d.name)
            shutil.copy2(tmp, tar)
            tmp.unlink()
            print(f"{d.name}: packed {tar.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s")
        out[d.name] = sha256_file(tar)
    rf_volume.commit()
    return out


@app.function(image=gpu_image(), cpu=0.5, memory=1024)
def fetch_upstream_recipes() -> dict:
    return {family: upstream_recipe(family) for family in ("yolov9", "rfdetr")}


@app.function(image=gpu_image(), volumes={config.RF_MOUNT: rf_volume}, cpu=1.0, memory=2048)
def dataset_facts(subset: str = "rf20vl") -> list[dict]:
    """Train/valid/test image counts per dataset, for cost projection."""
    root = Path(config.RF_MOUNT) / subset
    facts = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        row = {"dataset": d.name}
        for split in ("train", "valid", "test"):
            ann = d / split / "_annotations.coco.json"
            if ann.exists():
                data = json.loads(ann.read_text())
                row[split] = len(data["images"])
                if split == "train":
                    row["train_annotations"] = len(data["annotations"])
        facts.append(row)
    return facts
