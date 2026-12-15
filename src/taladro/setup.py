"""`taladro setup`: idempotent creation of every Modal resource Taladro needs.

Phase 0 scope: Modal Secrets built from `.env` (including the sandboxes' `taladro-modal` token),
Volumes, the deployed eval app and a check that the token reaches it.
Phase 1 adds the agent deploy key and the `master` ruleset (gitsetup.py). Phase 2 adds the
control app (control.py) and the `taladro-github` Secret it alone mounts.
Secret values are never printed or logged: only names are reported.
"""

from __future__ import annotations

import subprocess
import sys

import modal

from taladro import config, gitsetup

# Secret name -> the `.env` variables it carries.
SECRETS_FROM_ENV = {
    config.SECRET_OPENAI: ("OPENAI_API_KEY", "CODEX_MODEL"),
    config.SECRET_ROBOFLOW: ("ROBOFLOW_API_KEY",),
    config.SECRET_MODAL: ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
    config.SECRET_GITHUB: ("GITHUB_TOKEN", "GITHUB_REPO"),  # control app only (master merges)
}

VOLUMES = (config.COCO_VOLUME, config.WEIGHTS_VOLUME, config.RF_VOLUME)


def _existing(objects) -> set[str]:
    return {obj.name for obj in objects.list()}


def sync_secrets(env: dict[str, str]) -> None:
    """Create or replace each Secret so it always matches `.env`."""
    existing = _existing(modal.Secret.objects)
    for name, keys in SECRETS_FROM_ENV.items():
        if name in existing:
            modal.Secret.objects.delete(name)
        modal.Secret.objects.create(name, {key: env[key] for key in keys})
        print(f"secret {name}: {'updated' if name in existing else 'created'} ({', '.join(keys)})")


def ensure_volumes() -> None:
    existing = _existing(modal.Volume.objects)
    for name in VOLUMES:
        modal.Volume.objects.create(name, version=2, allow_existing=True)
        print(f"volume {name}: {'exists' if name in existing else 'created'}")


def check_modal_token(env: dict[str, str]) -> bool:
    """The `.env` token (the one sandboxes get) can look up the deployed eval app."""
    client = modal.Client.from_credentials(env["MODAL_TOKEN_ID"], env["MODAL_TOKEN_SECRET"])
    try:
        modal.Cls.from_name(
            config.EVAL_APP, "Evaluator", environment_name=config.MODAL_ENVIRONMENT, client=client
        ).hydrate()
    except Exception as exc:  # report the type only: messages could echo request details
        print(f"secret {config.SECRET_MODAL}: token check FAILED ({type(exc).__name__})")
        return False
    print(f"secret {config.SECRET_MODAL}: token reaches {config.EVAL_APP}")
    return True


def deploy_apps() -> None:
    for module in ("taladro.eval_app", "taladro.control", "taladro.sealed_app"):
        subprocess.run(
            [sys.executable, "-m", "modal", "deploy", "-m", module],
            check=True,
            cwd=config.REPO_ROOT,
        )


def run() -> int:
    env = config.load_env()
    missing = config.missing_env(env)
    if missing:
        print(f"setup: missing in .env: {', '.join(missing)}")
        return 1
    sync_secrets(env)
    gitsetup.run(env)
    ensure_volumes()
    deploy_apps()
    if not check_modal_token(env):
        return 1
    print("setup: done")
    return 0
