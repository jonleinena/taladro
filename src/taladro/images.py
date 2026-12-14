"""Named Modal images. One GPU image serves eval, data prep and RF20 fine-tunes."""

from __future__ import annotations

import modal

from taladro import config


def gpu_image() -> modal.Image:
    """LibreYOLO (+ RF-DETR extras), va-bench at its pinned commit, and the taladro package."""
    return (
        modal.Image.debian_slim(python_version=config.PYTHON_VERSION)
        .apt_install("git", "libgl1", "libglib2.0-0", "unzip", "aria2")
        .uv_pip_install(
            f"libreyolo[rfdetr,rfdetr-train,fast-eval]=={config.LIBREYOLO_VERSION}",
            "vision-analysis-benchmark[rf100vl] @ "
            f"git+{config.VA_BENCH_URL}@{config.VA_BENCH_COMMIT}",
            f"rf100vl=={config.RF100VL_VERSION}",
            "pyyaml>=6.0",
        )
        .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        .add_local_python_source("taladro")
    )
