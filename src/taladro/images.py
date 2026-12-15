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


def agent_image() -> modal.Image:
    """CPU sandbox for one Codex agent: Codex CLI, git + ssh, CPU torch + LibreYOLO (to read and
    probe weights locally), and the taladro package (`taladro eval|status|weights`)."""
    return (
        modal.Image.debian_slim(python_version=config.PYTHON_VERSION)
        .apt_install(
            "git", "openssh-client", "curl", "ca-certificates", "ripgrep", "libgl1", "libglib2.0-0"
        )
        .run_commands(
            "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
            "apt-get install -y nodejs",
            f"npm install -g @openai/codex@{config.CODEX_CLI_VERSION}",
        )
        .uv_pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
        .uv_pip_install(
            f"libreyolo=={config.LIBREYOLO_VERSION}",
            "modal>=1.7.0",
            "python-dotenv>=1.0",
            "pyyaml>=6.0",
            "matplotlib",
            "numpy",
        )
        .run_commands(
            "printf '#!/bin/sh\\nexec python -m taladro.cli \"$@\"\\n' > /usr/local/bin/taladro",
            "chmod +x /usr/local/bin/taladro",
        )
        .env(
            {
                "PYTHONUNBUFFERED": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "MODAL_ENVIRONMENT": config.MODAL_ENVIRONMENT,
            }
        )
        # copy=True bakes the package into the image: a run pins its image by id
        # (Image.from_id), which does not carry local mounts
        .add_local_python_source("taladro", copy=True)
    )
