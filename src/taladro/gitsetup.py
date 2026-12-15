"""GitHub side of `taladro setup`: the agent deploy key and the `master` ruleset (SPEC section 3).

Uses `GITHUB_TOKEN` from `.env` only here, on your machine. The private deploy key goes straight
into a Modal Secret and is never printed or written to the repo.

Measured 2026-12-15: with the admin role bypassing in "always" mode, the agent deploy key could push
to `master` (deploy keys act with the owner's admin role on a personal repo). The admin bypass is
therefore "pull_request" only: nobody pushes to `master` directly, and the admin updates it by
merging a pull request (deploy keys cannot open one). The orchestrator's write path to `master` is
Phase 2: a ruleset bypass for deploy keys covers every deploy key, so it cannot single one out.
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
    """Block direct updates, force-pushes and deletion of `master`; the admin merges PRs only."""
    body = {
        "name": RULESET_NAME,
        "target": "branch",
        "enforcement": "active",
        "conditions": {"ref_name": {"include": ["refs/heads/master"], "exclude": []}},
        "rules": [{"type": "update"}, {"type": "deletion"}, {"type": "non_fast_forward"}],
        "bypass_actors": [
            {
                "actor_id": ADMIN_ROLE_ID,
                "actor_type": "RepositoryRole",
                "bypass_mode": "pull_request",
            }
        ],
    }
    existing = [
        r for r in _api(token, "GET", f"/repos/{repo}/rulesets") if r["name"] == RULESET_NAME
    ]
    if existing:
        current = _api(token, "GET", f"/repos/{repo}/rulesets/{existing[0]['id']}")
        if current.get("bypass_actors") == body["bypass_actors"]:
            print(f"ruleset {RULESET_NAME}: exists")
            return
        _api(token, "PUT", f"/repos/{repo}/rulesets/{existing[0]['id']}", body)
        print(f"ruleset {RULESET_NAME}: updated (admin bypass through pull requests only)")
        return
    _api(token, "POST", f"/repos/{repo}/rulesets", body)
    print(f"ruleset {RULESET_NAME}: created (admin bypass through pull requests only)")


def _gh_cli(*args: str, stdin: str | None = None) -> str:
    out = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"gh {args[0]} {args[1] if len(args) > 1 else ''}: {out.stderr[:300]}")
    return out.stdout


def ensure_val_repo(repo: str) -> None:
    """Private `taladro-val` scoreboard repo and the watcher's write deploy key (SPEC 3b).

    Uses your `gh` login, not GITHUB_TOKEN: the PAT is scoped to GITHUB_REPO only. The private key
    goes into the `taladro-git-val` Secret, which only the `taladro-sealed` watcher mounts.
    """
    val = f"{repo.split('/')[0]}/{config.VAL_REPO}"
    try:
        _gh_cli("repo", "view", val, "--json", "visibility")
        print(f"repo {val}: exists")
    except RuntimeError:
        _gh_cli(
            "repo",
            "create",
            val,
            "--private",
            "--add-readme",
            "--description",
            "Taladro val2017 scoreboard (private)",
        )
        print(f"repo {val}: created (private)")
    secrets = {s.name for s in modal.Secret.objects.list()}
    keys = json.loads(_gh_cli("api", f"/repos/{val}/keys"))
    on_github = [k for k in keys if k["title"] == config.SECRET_VAL]
    if config.SECRET_VAL in secrets and on_github:
        print(f"deploy key {config.SECRET_VAL}: exists")
        return
    for key in on_github:
        _gh_cli("api", "-X", "DELETE", f"/repos/{val}/keys/{key['id']}")
    private, public = _keypair(config.SECRET_VAL)
    body = json.dumps({"title": config.SECRET_VAL, "key": public, "read_only": False})
    _gh_cli("api", "-X", "POST", f"/repos/{val}/keys", "--input", "-", stdin=body)
    if config.SECRET_VAL in secrets:
        modal.Secret.objects.delete(config.SECRET_VAL)
    modal.Secret.objects.create(
        config.SECRET_VAL, {"VAL_SSH_KEY": private, "VAL_REPO_SSH": ssh_url(val)}
    )
    print(f"deploy key {config.SECRET_VAL}: created")


def run(env: dict[str, str]) -> None:
    repo = owner_repo(env["GITHUB_REPO"])
    ensure_agent_key(env["GITHUB_TOKEN"], repo)
    ensure_master_ruleset(env["GITHUB_TOKEN"], repo)
    ensure_val_repo(repo)
