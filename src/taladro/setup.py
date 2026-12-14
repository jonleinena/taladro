"""`taladro setup`: idempotent creation of every Modal resource Taladro needs.

Phase 0 scope: Modal Secrets built from `.env`, Volumes, the `taladro-modal` check and the
deployed eval app. Git deploy keys and the `master` ruleset arrive with Phase 1.
Secret values are never printed or logged: only names are reported.
"""

from __future__ import annotations

import subprocess
import sys

import modal

from taladro import config

# Secret name -> the `.env` variables it carries.
SECRETS_FROM_ENV = {
    config.SECRET_OPENAI: ("OPENAI_API_KEY", "CODEX_MODEL"),
    config.SECRET_ROBOFLOW: ("ROBOFLOW_API_KEY",),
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


def check_modal_token_secret() -> bool:
    if config.SECRET_MODAL in _existing(modal.Secret.objects):
        print(f"secret {config.SECRET_MODAL}: exists")
        return True
    print(
        f"secret {config.SECRET_MODAL}: MISSING. Create it once with "
        f"`modal secret create {config.SECRET_MODAL} MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=...`. "
        "Agent sandboxes need it from Phase 1 on."
    )
    return False


def deploy_eval_app() -> None:
    subprocess.run(
        [sys.executable, "-m", "modal", "deploy", "-m", "taladro.eval_app"],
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
    ensure_volumes()
    check_modal_token_secret()  # a warning in Phase 0; required from Phase 1
    deploy_eval_app()
    print("setup: done")
    return 0
