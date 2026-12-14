"""Builds the COCO splits on the `taladro-coco` Volume (once) and downloads RF20-VL.

Layout of the COCO Volume (mounted at config.COCO_MOUNT):

    train2017/  val2017/                     raw images
    annotations/instances_{train,val}2017.json
    splits/<split>.json                       COCO annotation file for that split
    splits/<split>.yaml                       LibreYOLO data config pointing at it
    splits/manifest.json                      seed, sizes and sha256 of every split file

Splits (SPEC section 4): dev is a fixed 5k slice of train2017, calib is train2017 minus dev,
sealed is val2017, smoke is the first 8 images of dev (pipeline checks only).
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import modal

from taladro import config
from taladro.images import gpu_image

app = modal.App(config.DATA_APP)

coco_volume = modal.Volume.from_name(config.COCO_VOLUME, version=2)
rf_volume = modal.Volume.from_name(config.RF_VOLUME, version=2)

COCO_URLS = {
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
}
EXPECTED_IMAGES = {"val2017": 5000, "train2017": 118287}

SPLIT_IMAGE_DIR = {
    "smoke": "train2017",
    "dev": "train2017",
    "calib": "train2017",
    "sealed": "val2017",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def subset_annotations(full: dict, image_ids: list[int]) -> dict:
    """COCO annotation dict restricted to `image_ids`, keeping their order."""
    wanted = set(image_ids)
    by_id = {img["id"]: img for img in full["images"]}
    return {
        "info": full.get("info", {}),
        "licenses": full.get("licenses", []),
        "categories": full["categories"],
        "images": [by_id[i] for i in image_ids],
        "annotations": [a for a in full["annotations"] if a["image_id"] in wanted],
    }


def split_image_ids(train_ids: list[int], dev_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic dev/calib partition of train2017 image ids."""
    ordered = sorted(train_ids)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    dev = sorted(ordered[:dev_size])
    calib = sorted(ordered[dev_size:])
    return dev, calib


def data_yaml(split: str, categories: list[dict]) -> str:
    names = [c["name"] for c in sorted(categories, key=lambda c: c["id"])]
    lines = [
        f"path: {config.COCO_MOUNT}",
        f"val: {SPLIT_IMAGE_DIR[split]}",
        "annotations:",
        f"  val: splits/{split}.json",
        f"nc: {len(names)}",
        "names:",
        *[f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)],
    ]
    return "\n".join(lines) + "\n"


def _download_and_extract(name: str, root: Path) -> None:
    marker = root / f".done-{name}"
    if marker.exists():
        print(f"{name}: already present")
        return
    archive = Path("/tmp") / f"{name}.zip"
    t0 = time.time()
    subprocess.run(
        [
            "aria2c",
            "-x",
            "16",
            "-s",
            "16",
            "--summary-interval=60",
            "--console-log-level=warn",
            "-d",
            str(archive.parent),
            "-o",
            archive.name,
            COCO_URLS[name],
        ],
        check=True,
    )
    print(f"{name}: downloaded {archive.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
    t0 = time.time()
    subprocess.run(["unzip", "-q", "-o", str(archive), "-d", str(root)], check=True)
    archive.unlink()
    if name in EXPECTED_IMAGES:
        count = sum(1 for _ in (root / name).iterdir())
        if count != EXPECTED_IMAGES[name]:
            raise RuntimeError(f"{name}: expected {EXPECTED_IMAGES[name]} images, found {count}")
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(f"{name}: extracted in {time.time() - t0:.0f}s")
    coco_volume.commit()


@app.function(
    image=gpu_image(),
    volumes={config.COCO_MOUNT: coco_volume},
    cpu=2.0,
    memory=8192,
    timeout=4 * 3600,
)
def prepare_coco() -> dict:
    """Download COCO 2017 and write every split. Idempotent."""
    root = Path(config.COCO_MOUNT)
    for name in ("annotations", "val2017", "train2017"):
        _download_and_extract(name, root)

    splits_dir = root / "splits"
    manifest_path = splits_dir / "manifest.json"
    if manifest_path.exists():
        print("splits: already built")
        return json.loads(manifest_path.read_text())

    splits_dir.mkdir(exist_ok=True)
    train = json.loads((root / "annotations/instances_train2017.json").read_text())
    val = json.loads((root / "annotations/instances_val2017.json").read_text())
    dev_ids, calib_ids = split_image_ids(
        [img["id"] for img in train["images"]], config.DEV_SIZE, config.SPLIT_SEED
    )
    split_sets = {
        "smoke": subset_annotations(train, dev_ids[:8]),
        "dev": subset_annotations(train, dev_ids),
        "calib": subset_annotations(train, calib_ids),
        "sealed": val,
    }
    manifest: dict = {"seed": config.SPLIT_SEED, "dev_size": config.DEV_SIZE, "splits": {}}
    for split, ann in split_sets.items():
        json_path = splits_dir / f"{split}.json"
        json_path.write_text(json.dumps(ann))
        (splits_dir / f"{split}.yaml").write_text(data_yaml(split, ann["categories"]))
        manifest["splits"][split] = {
            "images": len(ann["images"]),
            "annotations": len(ann["annotations"]),
            "image_dir": SPLIT_IMAGE_DIR[split],
            "sha256": sha256_file(json_path),
        }
    if set(dev_ids) & set(calib_ids):
        raise RuntimeError("dev and calib overlap")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    coco_volume.commit()
    print(json.dumps(manifest, indent=2))
    return manifest


@app.function(
    image=gpu_image(),
    volumes={config.RF_MOUNT: rf_volume},
    secrets=[modal.Secret.from_name(config.SECRET_ROBOFLOW)],
    cpu=2.0,
    memory=8192,
    timeout=4 * 3600,
)
def download_rf(subset: str = "rf20vl") -> dict:
    """`va-bench rf100vl --download --subset <subset>` into the RF Volume. Idempotent."""
    data_dir = Path(config.RF_MOUNT) / subset
    t0 = time.time()
    subprocess.run(
        ["va-bench", "rf100vl", "--data-dir", str(data_dir), "--download", "--subset", subset],
        check=True,
    )
    rf_volume.commit()
    lock = data_dir / "versions.json"
    datasets = sorted(
        p.name for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    result = {
        "subset": subset,
        "datasets": datasets,
        "versions_sha256": sha256_file(lock),
        "seconds": time.time() - t0,
    }
    print(json.dumps(result, indent=2))
    return result
