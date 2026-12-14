"""GitHub side of `taladro setup`: the agent deploy key and the `master` ruleset (SPEC section 3).

Uses `GITHUB_TOKEN` from `.env` only here, on your machine. The private deploy key goes straight
into a Modal Secret and is never printed or written to the repo.

The orchestrator's write path to `master` is Phase 2: a ruleset bypass for deploy keys covers every
deploy key on the repo, so it cannot single out an orchestrator key. Until then only the repo admin
(you) can update `master`.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import modal

from taladro import config

AGENT_KEY_TITLE = "taladro-agent"
RULESET_NAME = "taladro-master"
ADMIN_ROLE_ID = 5  # GitHub's built-in "Repository admin" role


def owner_repo(url: str) -> str:
    """`https://github.com/o/r(.git)` or `git@github.com:o/r.git` -> `o/r`."""
    tail = url.split("github.com", 1)[1].lstrip(":/")
    return tail.removesuffix(".git").strip("/")


def ssh_url(repo: str) -> str:
    """`o/r` -> the SSH remote used by sandboxes with a deploy key."""
    return f"git@github.com:{repo}.git"


def _ssl_context():
    import ssl

    import certifi  # python.org builds ship without a CA bundle

    return ssl.create_default_context(cafile=certifi.where())


def _api(token: str, method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"GitHub API {method} {path}: HTTP {exc.code} {detail}") from None
    return json.loads(raw) if raw else None


def _keypair(comment: str) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "key"
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", comment, "-f", str(path), "-q"],
            check=True,
        )
        return path.read_text(), (path.with_suffix(".pub")).read_text().strip()


def ensure_agent_key(token: str, repo: str) -> None:
    """Write-access deploy key for all agents, private half in the `taladro-git-agent` Secret."""
    secrets = {s.name for s in modal.Secret.objects.list()}
    keys = _api(token, "GET", f"/repos/{repo}/keys")
    on_github = [k for k in keys if k["title"] == AGENT_KEY_TITLE]
    if config.SECRET_GIT_AGENT in secrets and on_github:
        print(f"deploy key {AGENT_KEY_TITLE}: exists (secret {config.SECRET_GIT_AGENT})")
        return
    for key in on_github:  # a key whose private half we no longer hold is useless
        _api(token, "DELETE", f"/repos/{repo}/keys/{key['id']}")
    private, public = _keypair(AGENT_KEY_TITLE)
    _api(
        token,
        "POST",
        f"/repos/{repo}/keys",
        {"title": AGENT_KEY_TITLE, "key": public, "read_only": False},
    )
    if config.SECRET_GIT_AGENT in secrets:
        modal.Secret.objects.delete(config.SECRET_GIT_AGENT)
    modal.Secret.objects.create(
        config.SECRET_GIT_AGENT, {"GIT_SSH_KEY": private, "GIT_REPO_SSH": ssh_url(repo)}
    )
    print(f"deploy key {AGENT_KEY_TITLE}: created (secret {config.SECRET_GIT_AGENT})")


def ensure_master_ruleset(token: str, repo: str) -> None:
    """Block updates, force-pushes and deletion of `master` for everyone but the repo admin."""
    existing = _api(token, "GET", f"/repos/{repo}/rulesets")
    if any(r["name"] == RULESET_NAME for r in existing):
        print(f"ruleset {RULESET_NAME}: exists")
        return
    _api(
        token,
        "POST",
        f"/repos/{repo}/rulesets",
        {
            "name": RULESET_NAME,
            "target": "branch",
            "enforcement": "active",
            "conditions": {"ref_name": {"include": ["refs/heads/master"], "exclude": []}},
            "rules": [{"type": "update"}, {"type": "deletion"}, {"type": "non_fast_forward"}],
            "bypass_actors": [
                {"actor_id": ADMIN_ROLE_ID, "actor_type": "RepositoryRole", "bypass_mode": "always"}
            ],
        },
    )
    print(f"ruleset {RULESET_NAME}: created (only the repo admin can update master)")


def run(env: dict[str, str]) -> None:
    repo = owner_repo(env["GITHUB_REPO"])
    ensure_agent_key(env["GITHUB_TOKEN"], repo)
    ensure_master_ruleset(env["GITHUB_TOKEN"], repo)
