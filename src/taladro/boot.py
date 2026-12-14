"""Agent sandbox entry point: git + Codex setup, then Codex in a restart loop until the deadline.

Runs as `python -m taladro.boot` inside the sandbox created by `taladro launch`. Everything it
prints goes to the sandbox log (Modal dashboard, `modal container logs`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from taladro import agent

KICKOFF = (
    "You are {agent} in Taladro run {run}. Read prompts/program.md (your instructions) and "
    "{directions} (your research direction) and {notes} if it exists, then work the loop until "
    "`taladro status` shows minutes_left below 3. Do not stop early: when one idea is exhausted, "
    "start the next."
)


def sh(
    *args: str, cwd: Path | None = None, check: bool = True, **kw
) -> subprocess.CompletedProcess:
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, cwd=cwd, check=check, text=True, **kw)


def setup_git(env: agent.AgentEnv) -> None:
    ssh = Path.home() / ".ssh"
    ssh.mkdir(mode=0o700, exist_ok=True)
    key = ssh / "id_ed25519"
    key.write_text(os.environ["GIT_SSH_KEY"].strip() + "\n")
    key.chmod(0o600)
    hosts = subprocess.run(
        ["ssh-keyscan", "-t", "ed25519", "github.com"], capture_output=True, text=True, check=True
    ).stdout
    (ssh / "known_hosts").write_text(hosts)
    sh("git", "clone", "-q", os.environ["GIT_REPO_SSH"], str(env.repo))
    sh("git", "config", "user.name", f"taladro {env.agent}", cwd=env.repo)
    sh("git", "config", "user.email", "agents@taladro.invalid", cwd=env.repo)
    remote = subprocess.run(
        ["git", "ls-remote", "--heads", "origin", env.branch],
        cwd=env.repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if remote:  # resume an existing branch (a sandbox lives at most 24h)
        sh("git", "checkout", "-q", "-b", env.branch, f"origin/{env.branch}", cwd=env.repo)
    else:
        sh("git", "checkout", "-q", "-b", env.branch, "origin/master", cwd=env.repo)
        sh("git", "push", "-q", "-u", "origin", env.branch, cwd=env.repo)


def setup_codex() -> None:
    sh("codex", "--version")
    subprocess.run(
        ["codex", "login", "--with-api-key"],
        input=os.environ["OPENAI_API_KEY"],
        text=True,
        check=True,
        capture_output=True,
    )
    print("codex login: ok", flush=True)


def run_codex(env: agent.AgentEnv) -> None:
    rel = env.dir.relative_to(env.repo)
    prompt = KICKOFF.format(
        agent=env.agent,
        run=env.run,
        directions=env.run_dir.relative_to(env.repo) / "directions" / f"{env.agent}.md",
        notes=rel / "notes.md",
    )
    session = 0
    while env.deadline - time.time() > 180:
        session += 1
        print(f"=== codex session {session}, {(env.deadline - time.time()) / 60:.0f} min left")
        cmd = [
            "codex",
            "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "-m",
            os.environ["CODEX_MODEL"],
            "-C",
            str(env.repo),
            prompt,
        ]
        try:
            subprocess.run(cmd, timeout=max(60, env.deadline - time.time() - 60), check=False)
        except subprocess.TimeoutExpired:
            print("codex session hit the deadline", flush=True)


def wrap_up(env: agent.AgentEnv) -> None:
    """Push the attempts recorded since the last kept commit. Not an improvement commit."""
    sh("git", "add", "-A", str(env.dir), cwd=env.repo, check=False)
    staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=env.repo).returncode
    if staged:
        sh("git", "commit", "-q", "-m", "results: end of session (no weight change)", cwd=env.repo)
    sh("git", "push", "-q", "origin", f"HEAD:refs/heads/{env.branch}", cwd=env.repo, check=False)


def main() -> int:
    env = agent.AgentEnv.from_environ()
    setup_git(env)
    setup_codex()
    base = agent.baseline(env)
    if "error" in base:
        print(base["error"], file=sys.stderr)
        return 1
    print(f"baseline dev mAP {base['mAP']:.5f} for parent {base['parent'][:12]}", flush=True)
    try:
        run_codex(env)
    finally:
        wrap_up(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
