"""Names, pins and local configuration shared by every Taladro module.

Resource names live here so that setup, the deployed apps and the CLI agree on them.
Secret values never live here: they come from `.env` (see SPEC section 0b).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- Pins -------------------------------------------------------------------------------------

PYTHON_VERSION = "3.12"
LIBREYOLO_VERSION = "1.8.0"
CODEX_CLI_VERSION = "0.177.4"  # measured working in sandboxes 2026-12-15
VA_BENCH_COMMIT = "25c39d6e275722b9c598ba43140f25bb13df777b"
VA_BENCH_URL = "https://github.com/LibreYOLO/vision-analysis-benchmark"
RF100VL_VERSION = "1.1.2"

# --- Modal resource names ---------------------------------------------------------------------

MODAL_ENVIRONMENT = "taladro"  # every Taladro resource lives in this Modal environment

EVAL_APP = "taladro-eval"
DATA_APP = "taladro-data"
AGENTS_APP = "taladro-agents"  # sandboxes of every run hang off this app
CONTROL_APP = "taladro-control"  # spawn/stop agents under the run caps, merge into master
SEALED_APP = "taladro-sealed"  # val2017 watcher: scores kept candidates, pushes to VAL_REPO
VAL_REPO = "taladro-val"  # private repo, same owner as GITHUB_REPO: the val2017 scoreboard

COCO_VOLUME = "taladro-coco"  # raw COCO + split annotation files (eval and data functions only)
WEIGHTS_VOLUME = "taladro-weights"  # weight blobs keyed by sha256
RF_VOLUME = "taladro-rf100vl"  # RF20-VL / RF100-VL datasets + fine-tune outputs

COCO_MOUNT = "/data/coco"
WEIGHTS_MOUNT = "/data/weights"
RF_MOUNT = "/data/rf100vl"

SECRET_OPENAI = "taladro-openai"
SECRET_ROBOFLOW = "taladro-roboflow"
SECRET_GIT_AGENT = "taladro-git-agent"
SECRET_GIT_ORCHESTRATOR = "taladro-git-orchestrator"
SECRET_MODAL = "taladro-modal"  # built by setup from MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env
SECRET_VAL = "taladro-git-val"  # write deploy key of VAL_REPO, mounted only by the watcher
SECRET_GITHUB = "taladro-github"  # GITHUB_TOKEN + GITHUB_REPO, mounted only by the control app

RUNS_DICT = "taladro-runs"  # run -> {"model", "usd_cap", ...}, written by `taladro launch`
SPEND_DICT = "taladro-spend"  # run -> GPU-USD charged by eval_dev
SCORES_DICT = "taladro-scores"  # "<model>:<split>:<gpu>:<weights id>" -> metrics
SEALED_DICT = "taladro-sealed"  # "<model>:sealed:<gpu>:<weights id>" -> metrics (watcher only)
AGENTS_DICT = "taladro-agents"  # run -> {name: {"sandbox_id", "started", "stopped"}}

ORCHESTRATOR = "orchestrator"  # its name in a run; branch <model>/<run>/orchestrator

# --- Hardware policy (user constraint, 2026-12-14: $30 total Modal credit) ----------------------

EVAL_GPUS = ("T4", "L4")  # validations only on these
# Chosen in Phase 0 (bench/costs.json: eval_gpu_choice). mAP differs across GPU types in the 5th
# decimal, so every score a run compares must come from this one GPU type.
EVAL_GPU = "T4"
TRAIN_GPU = "T4"  # RF20 fine-tunes
EVAL_CPU = 4.0
EVAL_MEMORY_MIB = 16384
TRAIN_CPU = 8.0
TRAIN_MEMORY_MIB = 32768

# Modal list prices in USD per second, read from https://modal.com/pricing on 2026-12-14.
GPU_USD_PER_SEC = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553}
CPU_CORE_USD_PER_SEC = 0.0000131
MEM_GIB_USD_PER_SEC = 0.00000222


def usd_per_sec(gpu: str | None, cpu: float, memory_mib: int) -> float:
    """Billed rate of one container with the given reservation."""
    gpu_rate = GPU_USD_PER_SEC[gpu] if gpu else 0.0
    return gpu_rate + cpu * CPU_CORE_USD_PER_SEC + (memory_mib / 1024) * MEM_GIB_USD_PER_SEC


# --- Models -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class BaseModel:
    key: str  # va-bench registry key
    weight_file: str  # LibreYOLO checkpoint name
    size: str
    imgsz: int
    family: str  # va-bench recipe family
    published_val2017_map: float  # va-bench results_full_gpu, LibreYOLO 1.1.1, same eval config


MODELS = {
    "yolo9s": BaseModel("yolov9s", "LibreYOLO9s.pt", "s", 640, "yolov9", 0.45724310807346347),
    "rfdetrn": BaseModel("rfdetr-n", "LibreRFDETRn.pt", "n", 384, "rfdetr", 0.4839878131991034),
}

# RF20 / RF100-VL transfer is measured only for these (SPEC 4b scope decision, 2026-12-14).
RF20_MODELS = ("yolo9s",)

# Frozen eval config (SPEC section 4).
EVAL_CONF = 0.001
EVAL_IOU = 0.6
EVAL_MAX_DET = 300

# --- Splits -----------------------------------------------------------------------------------

DEV_SIZE = 5000
SPLIT_SEED = 20261214
SPLITS = ("smoke", "dev", "calib", "sealed")

# --- Local .env -------------------------------------------------------------------------------

REQUIRED_ENV = (
    "OPENAI_API_KEY",
    "CODEX_MODEL",
    "GITHUB_REPO",
    "GITHUB_TOKEN",
    "ROBOFLOW_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
)


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read `.env` without exporting it to the process environment."""
    from dotenv import dotenv_values

    values = dotenv_values(path or REPO_ROOT / ".env")
    return {k: v for k, v in values.items() if v}


def missing_env(env: dict[str, str]) -> list[str]:
    return [name for name in REQUIRED_ENV if not env.get(name)]
