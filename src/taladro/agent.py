"""In-sandbox agent commands: `taladro eval`, `taladro status`, `taladro weights`.

Each sandbox runs one agent on its own branch `<model>/<run>/agent-<k>` and writes only inside
`exp/<model>/<run>/agent-<k>/`. `taladro eval` sends one edit to the deployed `eval_dev`, appends a
row to `results.tsv`, and on a dev improvement commits and pushes (the commit is the hill climb).
A discarded edit is deleted; its row stays in `results.tsv` and lands with the next commit.
The decision rule lives here, not in the agent's prompt, so every agent applies it the same way.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from taladro import config

FIELDS = (
    "time",
    "edit",
    "parent",
    "child",
    "dev_map",
    "delta",
    "status",
    "usd",
    "run_spent_usd",
    "idea",
)
EDIT_NAME = re.compile(r"^\d{4}_[a-z0-9_]+\.py$")


@dataclass(frozen=True)
class AgentEnv:
    run: str
    model: str
    agent: str  # "agent-<k>"
    repo: Path
    deadline: float  # unix time

    @classmethod
    def from_environ(cls) -> AgentEnv:
        return cls(
            run=os.environ["TALADRO_RUN"],
            model=os.environ["TALADRO_MODEL"],
            agent=os.environ["TALADRO_AGENT"],
            repo=Path(os.environ.get("TALADRO_REPO", "/work/repo")),
            deadline=float(os.environ["TALADRO_DEADLINE"]),
        )

    @property
    def branch(self) -> str:
        return f"{self.model}/{self.run}/{self.agent}"

    @property
    def run_dir(self) -> Path:
        return self.repo / "exp" / self.model / self.run

    @property
    def dir(self) -> Path:
        return self.run_dir / self.agent


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def append_result(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


def best_map(rows: list[dict]) -> float | None:
    """Branch best: the highest dev mAP among the baseline and kept rows."""
    scores = [float(r["dev_map"]) for r in rows if r["status"] in ("keep", "baseline")]
    return max(scores) if scores else None


def decide(dev_map: float, best: float | None) -> str:
    return "keep" if best is None or dev_map > best else "discard"


def idea_of(source: str) -> str:
    """First line of the edit's module docstring, for results.tsv and the commit message."""
    match = re.match(r'\s*(?:"""|\'\'\')\s*(.+?)\s*(?:\n|"""|\'\'\')', source)
    return (match.group(1) if match else "").replace("\t", " ")[:120]


def current_parent(env: AgentEnv) -> str:
    path = env.dir / "weights.sha256"
    return path.read_text().strip() if path.exists() else "base"


def _git(env: AgentEnv, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=env.repo, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _evaluator():
    import modal

    return modal.Cls.from_name(config.EVAL_APP, "Evaluator")()


def _remote(env: AgentEnv, parent: str, source: str | None, name: str, split: str) -> dict:
    payload = _evaluator().eval_dev.remote(env.run, env.agent, parent, source, name, split)
    return json.loads(payload)


def baseline(env: AgentEnv) -> dict:
    """Score the current parent (cached after the first call) and record it once."""
    env.dir.mkdir(parents=True, exist_ok=True)
    results = env.dir / "results.tsv"
    parent = current_parent(env)
    result = _remote(env, parent, None, "baseline", "dev")
    if "error" in result:
        return result
    if not any(r["status"] == "baseline" for r in read_results(results)):
        append_result(
            results,
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "edit": "-",
                "parent": parent[:12],
                "child": parent[:12],
                "dev_map": f"{result['mAP']:.5f}",
                "delta": "0",
                "status": "baseline",
                "usd": f"{result.get('usd', 0):.4f}",
                "run_spent_usd": f"{result.get('run_spent_usd', 0):.4f}",
                "idea": "parent weights, no edit",
            },
        )
    return result


def evaluate(env: AgentEnv, edit_path: Path, split: str = "dev") -> dict:
    """Score one edit file against the current parent; keep (commit + push) or discard it."""
    edit_path = edit_path.resolve()
    edits_dir = (env.dir / "edits").resolve()
    if edit_path.parent != edits_dir or not EDIT_NAME.match(edit_path.name):
        raise SystemExit(f"edit must be {edits_dir}/NNNN_<slug>.py (lowercase), got {edit_path}")
    source = edit_path.read_text()
    parent = current_parent(env)
    result = _remote(env, parent, source, edit_path.stem, split)
    if split != "dev":  # smoke runs check that an edit loads and runs; nothing is recorded
        return result

    results = env.dir / "results.tsv"
    rows = read_results(results)
    best = best_map(rows)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    row = {
        "time": stamp,
        "edit": edit_path.name,
        "parent": parent[:12],
        "usd": f"{result.get('usd', 0):.4f}",
        "run_spent_usd": f"{result.get('run_spent_usd', 0):.4f}",
        "idea": idea_of(source),
    }
    if "error" in result:
        if result.get("error_type") in ("BudgetExhausted", "Refused"):
            return result  # nothing ran: no row, keep the file
        append_result(results, dict(row, child="-", dev_map="", delta="", status="crash"))
        edit_path.unlink()
        result["status"] = "crash"
        return result

    status = decide(result["mAP"], best)
    delta = result["mAP"] - best if best is not None else 0.0
    append_result(
        results,
        dict(
            row,
            child=result["child"][:12],
            dev_map=f"{result['mAP']:.5f}",
            delta=f"{delta:+.5f}",
            status=status,
        ),
    )
    result.update(status=status, branch_best_before=best, delta=delta)
    if status == "keep":
        (env.dir / "weights.sha256").write_text(result["child"] + "\n")
        slug = edit_path.stem.split("_", 1)[1].replace("_", " ")
        message = f"dev {result['mAP']:.4f} ({delta:+.4f}) {slug}"
        _git(env, "add", "-A", str(env.dir))
        _git(env, "commit", "-q", "-m", message)
        _git(env, "push", "-q", "origin", f"HEAD:refs/heads/{env.branch}")
        result["commit"] = _git(env, "rev-parse", "--short", "HEAD")
    else:
        edit_path.unlink()
    return result


def status(env: AgentEnv) -> dict:
    import modal

    rows = read_results(env.dir / "results.tsv")
    spend = modal.Dict.from_name(config.SPEND_DICT).get(env.run, 0.0)
    caps = modal.Dict.from_name(config.RUNS_DICT).get(env.run, {})
    return {
        "branch": env.branch,
        "parent": current_parent(env),
        "branch_best_dev_map": best_map(rows),
        "attempts": sum(r["status"] in ("keep", "discard", "crash") for r in rows),
        "kept": sum(r["status"] == "keep" for r in rows),
        "run_spent_usd": round(spend, 4),
        "run_usd_cap": caps.get("usd_cap"),
        "minutes_left": round((env.deadline - time.time()) / 60, 1),
    }


def weights_path(env: AgentEnv, weights_id: str | None = None) -> Path:
    """Local copy of a weights blob (the parent by default), fetched from the weights Volume.

    The Volume is not mounted in sandboxes: a mount would not see blobs that eval_dev commits
    later, so blobs are downloaded on demand into /work/weights.
    """
    import modal

    from taladro import replay

    wid = weights_id or current_parent(env)
    if wid == replay.BASE:
        remote = f"base/{config.MODELS[env.model].weight_file}"
    else:
        remote = f"blobs/{wid}.pt"
    local = Path("/work/weights") / Path(remote).name
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        volume = modal.Volume.from_name(config.WEIGHTS_VOLUME)
        with tmp.open("wb") as handle:
            for chunk in volume.read_file(remote):
                handle.write(chunk)
        tmp.rename(local)
    return local
