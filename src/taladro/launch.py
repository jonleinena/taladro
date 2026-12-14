"""`taladro launch runs/<run>.yaml`: register the run's caps and start one sandbox per agent.

Phase 1 has no orchestrator: you are it. The run config lists the agents and their directions file;
the directions must already be on `master` under `exp/<model>/<run>/directions/` (agents clone
`master`). Caps live in the `taladro-runs` Dict, read by `eval_dev` on every call.
"""

from __future__ import annotations

import time
from pathlib import Path

import modal
import yaml

from taladro import config
from taladro.images import agent_image

AGENT_CPU = 2.0
AGENT_MEMORY_MIB = 8192


def load_run(path: Path) -> dict:
    run = yaml.safe_load(path.read_text())
    for key in ("run", "model", "hours", "usd_cap", "agents"):
        if key not in run:
            raise SystemExit(f"{path}: missing `{key}`")
    if run["model"] not in config.MODELS:
        raise SystemExit(f"{path}: unknown model {run['model']}")
    directions = config.REPO_ROOT / "exp" / run["model"] / run["run"] / "directions"
    for k in range(int(run["agents"])):
        if not (directions / f"agent-{k}.md").exists():
            raise SystemExit(f"missing {directions}/agent-{k}.md")
    return run


def launch(path: Path) -> list[str]:
    run = load_run(path)
    deadline = time.time() + float(run["hours"]) * 3600
    runs = modal.Dict.from_name(config.RUNS_DICT, create_if_missing=True)
    runs[run["run"]] = {
        "model": run["model"],
        "usd_cap": float(run["usd_cap"]),
        "agents": int(run["agents"]),
        "deadline": deadline,
    }
    app = modal.App.lookup(config.AGENTS_APP, create_if_missing=True)
    image = agent_image()
    coco = modal.Volume.from_name(config.COCO_VOLUME).read_only()
    secrets = [
        modal.Secret.from_name(config.SECRET_OPENAI),
        modal.Secret.from_name(config.SECRET_GIT_AGENT),
        modal.Secret.from_name(config.SECRET_MODAL),
    ]
    ids = []
    with modal.enable_output():
        for k in range(int(run["agents"])):
            sb = modal.Sandbox.create(
                "python",
                "-m",
                "taladro.boot",
                app=app,
                name=f"{run['run']}-agent-{k}",
                image=image,
                secrets=secrets,
                env={
                    "TALADRO_RUN": run["run"],
                    "TALADRO_MODEL": run["model"],
                    "TALADRO_AGENT": f"agent-{k}",
                    "TALADRO_DEADLINE": str(deadline),
                    "TALADRO_REPO": "/work/repo",
                },
                volumes={config.COCO_MOUNT: coco},
                timeout=int(float(run["hours"]) * 3600) + 900,
                cpu=AGENT_CPU,
                memory=AGENT_MEMORY_MIB,
                workdir="/work",
            )
            print(f"agent-{k}: sandbox {sb.object_id}")
            ids.append(sb.object_id)
    return ids
