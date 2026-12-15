"""In-sandbox orchestrator commands: `taladro report|agents|publish|promote` (SPEC section 2b).

The orchestrator works on its own branch `<model>/<run>/orchestrator` and writes only
`exp/<model>/<run>/directions/`, `findings.md` and `BEST`. It reaches `master` only through the
deployed `control.merge` (a pull request merged with the PAT the control app holds), and starts or
stops agents only through `control.spawn` / `control.stop`, which enforce the run caps.
"""

from __future__ import annotations

import subprocess
import time

from taladro import agent, config

STUCK_AFTER = 6  # attempts without a kept commit


def _control(name: str):
    import modal

    return modal.Function.from_name(config.CONTROL_APP, name)


def _git(env: agent.AgentEnv, *args: str, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=env.repo, check=check, capture_output=True, text=True)
    return out.stdout.strip()


def summarize(rows: list[dict]) -> dict:
    """One agent's climb from its results.tsv rows."""
    attempts = [r for r in rows if r["status"] in ("keep", "discard", "crash")]
    since_keep = 0
    for r in reversed(attempts):
        if r["status"] == "keep":
            break
        since_keep += 1
    base = next((float(r["dev_map"]) for r in rows if r["status"] == "baseline"), None)
    best = agent.best_map(rows)
    return {
        "best_dev_map": best,
        "gain_over_base": round(best - base, 5) if best is not None and base is not None else None,
        "attempts": len(attempts),
        "kept": sum(r["status"] == "keep" for r in attempts),
        "crashes": sum(r["status"] == "crash" for r in attempts),
        "attempts_since_keep": since_keep,
        "stuck": since_keep >= STUCK_AFTER,
        "adopted": [r["edit"] for r in rows if r["status"] == "adopt"],
        "recent": [
            f"{r['status']:7} {r['dev_map'] or '-':>8} {r['delta'] or '':>9}  {r['idea']}"
            for r in attempts[-8:]
        ],
    }


def report(env: agent.AgentEnv) -> dict:
    from taladro import plot

    rows = plot._run_rows(env.model, env.run, repo=env.repo)
    agents = {name: summarize(r) for name, r in sorted(rows.items())}
    scored = {k: v for k, v in agents.items() if v["best_dev_map"] is not None}
    leader = max(scored, key=lambda k: scored[k]["best_dev_map"]) if scored else None
    _git(env, "fetch", "-q", "origin", "master")
    best_file = agent._show(env, "origin/master", env.run_dir / "BEST")
    return {
        "minutes_left": round((env.deadline - time.time()) / 60, 1),
        "leader": leader,
        "leader_dev_map": scored[leader]["best_dev_map"] if leader else None,
        "BEST_on_master": best_file.strip() if best_file else None,
        "sandboxes": _control("agents").remote(env.run),
        "agents": agents,
    }


def _sync_master(env: agent.AgentEnv) -> None:
    _git(env, "fetch", "-q", "origin", "master")
    _git(env, "merge", "-q", "--no-edit", "origin/master")


def publish(env: agent.AgentEnv, message: str) -> dict:
    """Commit directions/, findings.md and BEST on the orchestrator branch and merge to master."""
    _sync_master(env)
    paths = [p for p in ("directions", "findings.md", "BEST") if (env.run_dir / p).exists()]
    _git(env, "add", "-A", *[str(env.run_dir / p) for p in paths])
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=env.repo).returncode:
        _git(env, "commit", "-q", "-m", message)
    _git(env, "push", "-q", "origin", f"HEAD:refs/heads/{env.branch}")
    return _control("merge").remote(env.run, env.branch, f"orchestrator: {message}")


def promote(env: agent.AgentEnv, name: str) -> dict:
    """Merge an agent's branch into master and point BEST at its current weights."""
    from taladro import plot

    rows = plot._run_rows(env.model, env.run, repo=env.repo).get(name)
    if not rows:
        return {"error": f"no results for {name}"}
    best = agent.best_map(rows)
    branch = f"{env.model}/{env.run}/{name}"
    ref = f"origin/{branch}"
    weights = agent._show(env, ref, env.run_dir / name / "weights.sha256")
    if not weights:
        return {"error": f"{name} has no kept weights"}
    merged = _control("merge").remote(env.run, branch, f"promote {name} (dev {best:.4f})")
    if "error" in merged:
        return merged
    commit = _git(env, "rev-parse", "--short", ref)
    (env.run_dir / "BEST").write_text(f"{name}\t{commit}\t{best:.5f}\t{weights.strip()}\n")
    published = publish(env, f"BEST {name}@{commit} dev {best:.4f}")
    return {"merged": merged, "published": published}


def finish(env: agent.AgentEnv) -> dict:
    """End of run: promote the leader if BEST does not already point at its score."""
    out = report(env)
    leader, best = out["leader"], out["leader_dev_map"]
    climb = out["agents"].get(leader, {})
    if leader is None or (climb["kept"] == 0 and not climb["adopted"]):
        return {"promoted": None, "reason": "no kept improvement"}
    current = out["BEST_on_master"]
    if current and float(current.split("\t")[2]) >= best:
        return {"promoted": None, "reason": f"BEST already {current.split(chr(9))[2]}"}
    return {"promoted": leader, "result": promote(env, leader)}
