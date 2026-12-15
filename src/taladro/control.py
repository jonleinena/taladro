"""Deployed control app: start and stop a run's sandboxes under its caps, and merge into `master`.

The orchestrator (and `taladro launch`) only ever start or stop sandboxes through `spawn` / `stop`,
which enforce the run caps written by `taladro launch` (SPEC section 2b): max agents running at
once, max agents per run, the GPU-USD budget and the deadline.

`merge` is the orchestrator's only write path to `master` (SPEC section 3): it opens a pull
request from a branch of the run and merges it with `GITHUB_TOKEN`, which lives in the
`taladro-github` Secret that only this app mounts. It refuses any branch whose diff touches files
outside the paths that branch owns, so harness code never reaches `master` this way.
"""

from __future__ import annotations

import re
import time

import modal

from taladro import config

app = modal.App(config.CONTROL_APP)

image = (
    modal.Image.debian_slim(python_version=config.PYTHON_VERSION)
    .uv_pip_install("modal>=1.7.0", "certifi", "pyyaml>=6.0", "python-dotenv>=1.0")
    .add_local_python_source("taladro")
)

runs_dict = modal.Dict.from_name(config.RUNS_DICT, create_if_missing=True)
spend_dict = modal.Dict.from_name(config.SPEND_DICT, create_if_missing=True)
agents_dict = modal.Dict.from_name(config.AGENTS_DICT, create_if_missing=True)

AGENT_NAME = re.compile(r"^agent-\d+$")
AGENT_CPU = 2.0
AGENT_MEMORY_MIB = 8192
MIN_MINUTES_TO_SPAWN = 15  # a new agent needs time to read, probe and evaluate


class Refused(Exception):
    pass


def _caps(run: str) -> dict:
    caps = runs_dict.get(run)
    if caps is None:
        raise Refused(f"unknown run {run!r}")
    return caps


def _spawn_caps(run: str) -> dict:
    caps = _caps(run)
    missing = [k for k in ("image_id", "max_running", "max_total", "deadline") if k not in caps]
    if missing:
        raise Refused(f"run {run!r} has no {missing}: launched before Phase 2, relaunch it")
    return caps


def _alive(entry: dict) -> bool:
    if entry.get("stopped"):
        return False
    try:
        return modal.Sandbox.from_id(entry["sandbox_id"]).poll() is None
    except Exception:  # sandbox gone from Modal's records
        return False


def _registry(run: str) -> dict[str, dict]:
    return dict(agents_dict.get(run, {}))


def _repo() -> str:
    import os

    from taladro import gitsetup

    return gitsetup.owner_repo(os.environ["GITHUB_REPO"])


def _gh(method: str, path: str, body: dict | None = None):
    import os

    from taladro import gitsetup

    return gitsetup._api(os.environ["GITHUB_TOKEN"], method, path, body)


def _directions_on_master(caps: dict, run: str, name: str) -> bool:
    path = f"exp/{caps['model']}/{run}/directions/{name}.md"
    try:
        _gh("GET", f"/repos/{_repo()}/contents/{path}?ref=master")
        return True
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise


def _check_spawn(run: str, name: str, caps: dict, registry: dict) -> None:
    if name != config.ORCHESTRATOR and not AGENT_NAME.match(name):
        raise Refused(f"name must be agent-<k> or {config.ORCHESTRATOR}, got {name!r}")
    if name in registry and _alive(registry[name]):
        raise Refused(f"{name} is already running")
    minutes_left = (caps["deadline"] - time.time()) / 60
    if minutes_left < MIN_MINUTES_TO_SPAWN:
        raise Refused(f"only {minutes_left:.0f} min left in the run")
    if name == config.ORCHESTRATOR:
        return
    spent = spend_dict.get(run, 0.0)
    if spent >= caps["usd_cap"]:
        raise Refused(f"run budget exhausted: {spent:.2f} of {caps['usd_cap']:.2f} USD")
    agents = {k: v for k, v in registry.items() if k != config.ORCHESTRATOR}
    running = sum(_alive(v) for v in agents.values())
    if running >= caps["max_running"]:
        raise Refused(f"{running} agents running, max_running is {caps['max_running']}")
    if name not in agents and len(agents) >= caps["max_total"]:
        raise Refused(f"{len(agents)} agents used, max_total is {caps['max_total']}")
    if not _directions_on_master(caps, run, name):
        raise Refused(f"publish directions/{name}.md to master first (taladro publish)")


@app.function(image=image, secrets=[modal.Secret.from_name(config.SECRET_GITHUB)], timeout=600)
def spawn(run: str, name: str) -> dict:
    """Start the sandbox for `name` (agent-<k> or orchestrator) in `run`, within the caps."""
    try:
        caps = _spawn_caps(run)
        registry = _registry(run)
        _check_spawn(run, name, caps, registry)
    except Refused as exc:
        return {"error": str(exc), "error_type": "Refused"}
    sb = modal.Sandbox.create(
        "python",
        "-m",
        "taladro.boot",
        app=modal.App.lookup(config.AGENTS_APP, create_if_missing=True),
        name=f"{run}-{name}",
        tags={"run": run, "agent": name},
        image=modal.Image.from_id(caps["image_id"]),
        secrets=[
            modal.Secret.from_name(config.SECRET_OPENAI),
            modal.Secret.from_name(config.SECRET_GIT_AGENT),
            modal.Secret.from_name(config.SECRET_MODAL),
        ],
        env={
            "TALADRO_RUN": run,
            "TALADRO_MODEL": caps["model"],
            "TALADRO_AGENT": name,
            "TALADRO_DEADLINE": str(caps["deadline"]),
            "TALADRO_REPO": "/work/repo",
            "TALADRO_PARENT": caps.get("parent", "base"),
        },
        volumes={config.COCO_MOUNT: modal.Volume.from_name(config.COCO_VOLUME).read_only()},
        timeout=int(caps["deadline"] - time.time()) + 900,
        cpu=AGENT_CPU,
        memory=AGENT_MEMORY_MIB,
        workdir="/work",
    )
    registry = _registry(run)
    registry[name] = {"sandbox_id": sb.object_id, "started": time.time(), "stopped": None}
    agents_dict[run] = registry
    return {"name": name, "sandbox_id": sb.object_id}


@app.function(image=image, timeout=120)
def stop(run: str, name: str) -> dict:
    registry = _registry(run)
    if name not in registry:
        return {"error": f"{name} was never started in {run}", "error_type": "Refused"}
    entry = registry[name]
    if _alive(entry):
        modal.Sandbox.from_id(entry["sandbox_id"]).terminate()
    entry["stopped"] = time.time()
    agents_dict[run] = registry
    return {"name": name, "stopped": True}


@app.function(image=image, timeout=120)
def agents(run: str) -> dict:
    caps = runs_dict.get(run, {})
    registry = _registry(run)
    rows = [
        {
            "name": name,
            "running": _alive(entry),
            "minutes_since_start": round((time.time() - entry["started"]) / 60, 1),
        }
        for name, entry in sorted(registry.items())
    ]
    return {
        "agents": rows,
        "max_running": caps.get("max_running"),
        "max_total": caps.get("max_total"),
        "run_spent_usd": round(spend_dict.get(run, 0.0), 4),
        "run_usd_cap": caps.get("usd_cap"),
    }


def allowed_paths(model: str, run: str, branch: str) -> tuple[str, ...]:
    """Paths a branch of the run may change on `master`."""
    base = f"exp/{model}/{run}/"
    owner = branch.removeprefix(f"{model}/{run}/")
    if owner == config.ORCHESTRATOR:
        return (base + "directions/", base + "findings.md", base + "BEST", base + owner + "/")
    if AGENT_NAME.match(owner):
        return (base + owner + "/",)
    return ()


def _open_pull(repo: str, branch: str, title: str) -> int:
    owner = repo.split("/")[0]
    existing = _gh("GET", f"/repos/{repo}/pulls?state=open&head={owner}:{branch}&base=master")
    if existing:
        return existing[0]["number"]
    body = {"title": title, "head": branch, "base": "master", "body": "taladro control.merge"}
    return _gh("POST", f"/repos/{repo}/pulls", body)["number"]


@app.function(image=image, secrets=[modal.Secret.from_name(config.SECRET_GITHUB)], timeout=300)
def merge(run: str, branch: str, title: str) -> dict:
    """Merge a branch of the run into `master` through a pull request, if its diff is in bounds."""
    try:
        caps = _caps(run)
    except Refused as exc:
        return {"error": str(exc), "error_type": "Refused"}
    allowed = allowed_paths(caps["model"], run, branch)
    if not allowed:
        return {"error": f"{branch} is not a branch of run {run}", "error_type": "Refused"}
    repo = _repo()
    try:
        cmp = _gh("GET", f"/repos/{repo}/compare/master...{branch}")
    except RuntimeError as exc:
        return {"error": f"cannot compare {branch} with master: {exc}", "error_type": "Refused"}
    if cmp["ahead_by"] == 0:
        return {"merged": False, "reason": "nothing to merge"}
    files = [f["filename"] for f in cmp.get("files", [])]
    if len(files) >= 300:  # the compare API lists at most 300 files
        return {"error": "diff too large to check (300+ files)", "error_type": "Refused"}
    outside = [f for f in files if not f.startswith(allowed)]
    if outside:
        error = f"diff touches paths outside {allowed}: {outside[:5]}"
        return {"error": error, "error_type": "Refused"}
    number = _open_pull(repo, branch, title[:200])
    last = None
    for _ in range(10):  # GitHub computes mergeability asynchronously after the PR opens
        try:
            out = _gh(
                "PUT",
                f"/repos/{repo}/pulls/{number}/merge",
                {"merge_method": "merge", "commit_title": title[:200]},
            )
            return {"merged": True, "pull": number, "sha": out["sha"], "files": len(files)}
        except RuntimeError as exc:
            last = str(exc)
            if "HTTP 405" not in last and "HTTP 409" not in last:
                break
            time.sleep(3)
    return {"error": f"merge of PR #{number} failed: {last}", "error_type": "MergeFailed"}
