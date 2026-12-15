"""`taladro launch runs/<run>.yaml`: register the run's caps, build its image, start its sandboxes.

The run config sets the caps the control app enforces (SPEC section 2b): `usd_cap` (GPU-USD for
eval_dev), `max_running` and `max_total` agents, `hours`. `parent` (a weights id, default the
base checkpoint) is where every agent starts, so a run can continue from an earlier run's BEST.
`agents` is how many start at launch
(agent-0 .. agent-<n-1>); with `orchestrator: true` the orchestrator starts too and spawns or stops
agents within the caps, waking every `wake_minutes`. Directions for the initial agents must already
be on `master` under `exp/<model>/<run>/directions/` (agents read them from `master`).

The agent image is built once here and pinned by id in the run's caps, so every sandbox of a run,
including those the orchestrator spawns later, runs the same harness.
"""

from __future__ import annotations

import time
from pathlib import Path

import modal
import yaml

from taladro import config
from taladro.images import agent_image

DEFAULTS = {"orchestrator": False, "wake_minutes": 60}


def load_run(path: Path) -> dict:
    run = yaml.safe_load(path.read_text())
    for key in ("run", "model", "hours", "usd_cap", "agents"):
        if key not in run:
            raise SystemExit(f"{path}: missing `{key}`")
    if run["model"] not in config.MODELS:
        raise SystemExit(f"{path}: unknown model {run['model']}")
    run = {**DEFAULTS, **run}
    run.setdefault("max_running", int(run["agents"]))
    run.setdefault("max_total", int(run["max_running"]))
    if int(run["agents"]) > int(run["max_running"]):
        raise SystemExit(f"{path}: agents > max_running")
    directions = config.REPO_ROOT / "exp" / run["model"] / run["run"] / "directions"
    for k in range(int(run["agents"])):
        if not (directions / f"agent-{k}.md").exists():
            raise SystemExit(f"missing {directions}/agent-{k}.md")
    return run


def launch(path: Path) -> list[dict]:
    run = load_run(path)
    app = modal.App.lookup(config.AGENTS_APP, create_if_missing=True)
    image = agent_image()
    with modal.enable_output():
        image.build(app)
    runs = modal.Dict.from_name(config.RUNS_DICT, create_if_missing=True)
    runs[run["run"]] = {
        "model": run["model"],
        "usd_cap": float(run["usd_cap"]),
        "max_running": int(run["max_running"]),
        "max_total": int(run["max_total"]),
        "wake_minutes": float(run["wake_minutes"]),
        "deadline": time.time() + float(run["hours"]) * 3600,
        "image_id": image.object_id,
        "parent": str(run.get("parent", "base")),  # weights id every agent starts from
    }
    spawn = modal.Function.from_name(config.CONTROL_APP, "spawn")
    names = [f"agent-{k}" for k in range(int(run["agents"]))]
    if run["orchestrator"]:
        names.append(config.ORCHESTRATOR)
    started = []
    for name in names:
        result = spawn.remote(run["run"], name)
        print(f"{name}: {result}")
        started.append(result)
    return started
