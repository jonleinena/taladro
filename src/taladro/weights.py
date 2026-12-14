"""Weight blobs on the `taladro-weights` Volume. Runs inside Modal containers that mount it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import modal

from taladro import config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_base(model_key: str, volume: modal.Volume) -> Path:
    """Base checkpoint on the weights Volume, downloaded from LibreYOLO's HF repo the first time."""
    spec = config.MODELS[model_key]
    path = Path(config.WEIGHTS_MOUNT) / "base" / spec.weight_file
    if path.exists():
        return path
    volume.reload()
    if not path.exists():
        from libreyolo.utils.download import download_weights

        download_weights(str(path), spec.size)
        volume.commit()
    return path
