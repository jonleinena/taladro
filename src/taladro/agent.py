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
    """Branch best: the highest dev mAP among the baseline, kept and adopted rows since the
    latest baseline (a new baseline means the branch restarted from different weights)."""
    starts = [i for i, r in enumerate(rows) if r["status"] == "baseline"]
    rows = rows[starts[-1] :] if starts else rows
    scores = [float(r["dev_map"]) for r in rows if r["status"] in ("keep", "baseline", "adopt")]
    return max(scores) if scores else None


def decide(dev_map: float, best: float | None) -> str:
    return "keep" if best is None or dev_map > best else "discard"


def idea_of(source: str) -> str:
    """First line of the edit's module docstring, for results.tsv and the commit message."""
    match = re.match(r'\s*(?:"""|\'\'\')\s*(.+?)\s*(?:\n|"""|\'\'\')', source)
    return (match.group(1) if match else "").replace("\t", " ")[:120]


def current_parent(env: AgentEnv) -> str:
    """This branch's weights: its last kept child, else the run's starting point (TALADRO_PARENT,
    from `parent` in the run config), else the base checkpoint."""
    path = env.dir / "weights.sha256"
    if path.exists():
        return path.read_text().strip()
    return os.environ.get("TALADRO_PARENT") or "base"


def _git(env: AgentEnv, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=env.repo, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _show(env: AgentEnv, ref: str, path: Path | str) -> str | None:
    """A file at `ref` (e.g. origin/master), or None if it does not exist there."""
    rel = Path(path).relative_to(env.repo) if Path(path).is_absolute() else Path(path)
    out = subprocess.run(
        ["git", "show", f"{ref}:{rel.as_posix()}"], cwd=env.repo, capture_output=True, text=True
    )
    return out.stdout if out.returncode == 0 else None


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
    rows = read_results(results)
    if not any(r["status"] == "baseline" and r["child"] == parent[:12] for r in rows):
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


def news(env: AgentEnv) -> str:
    """The orchestrator's current word on `master`: this agent's direction, findings and BEST."""
    _git(env, "fetch", "-q", "origin", "master")
    parts = []
    for path in (
        env.run_dir / "directions" / f"{env.agent}.md",
        env.run_dir / "findings.md",
        env.run_dir / "BEST",
    ):
        text = _show(env, "origin/master", path)
        rel = path.relative_to(env.repo)
        parts.append(f"===== {rel} (origin/master)\n{text.strip() if text else '(none yet)'}\n")
    return "\n".join(parts)


def adopt(env: AgentEnv, other: str) -> dict:
    """Continue from another agent's current weights when its branch best beats ours.

    Records the source in PARENT and an `adopt` row (the adopted dev mAP becomes this branch's
    best), then commits and pushes. Later edits apply on top of the adopted weights.
    """
    if other == env.agent:
        raise SystemExit("cannot adopt your own branch")
    branch = f"{env.model}/{env.run}/{other}"
    _git(env, "fetch", "-q", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
    ref = f"origin/{branch}"
    other_dir = env.run_dir / other
    weights = _show(env, ref, other_dir / "weights.sha256")
    rows_text = _show(env, ref, other_dir / "results.tsv")
    if not weights or not rows_text:
        raise SystemExit(f"{other} has no kept weights yet")
    import io

    their_best = best_map(list(csv.DictReader(io.StringIO(rows_text), delimiter="\t")))
    results = env.dir / "results.tsv"
    ours = best_map(read_results(results))
    if their_best is None or (ours is not None and their_best <= ours):
        raise SystemExit(f"{other} best {their_best} does not beat this branch's best {ours}")
    commit = _git(env, "rev-parse", "--short", ref)
    weights_id = weights.strip()
    parent = current_parent(env)
    (env.dir / "weights.sha256").write_text(weights_id + "\n")
    (env.dir / "PARENT").write_text(f"{other} {commit} {weights_id}\n")
    append_result(
        results,
        {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "edit": f"adopt:{other}@{commit}",
            "parent": parent[:12],
            "child": weights_id[:12],
            "dev_map": f"{their_best:.5f}",
            "delta": f"{their_best - ours:+.5f}" if ours is not None else "0",
            "status": "adopt",
            "usd": "0",
            "run_spent_usd": "",
            "idea": f"continue from {other}'s chain",
        },
    )
    _git(env, "add", "-A", str(env.dir))
    _git(env, "commit", "-q", "-m", f"adopt {other}@{commit} (dev {their_best:.4f})")
    _git(env, "push", "-q", "origin", f"HEAD:refs/heads/{env.branch}")
    return {"adopted": other, "commit": commit, "dev_map": their_best, "weights": weights_id}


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
