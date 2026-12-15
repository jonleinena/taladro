"""Live val2017 scoreboard (SPEC section 3b): a scheduled watcher, deployed as `taladro-sealed`.

Every few minutes `watch` reads every agent branch's `results.tsv` through the GitHub API, finds the
kept candidates (rows with status `keep` or `adopt`, plus each run's starting weights), resolves
each to its full weights id on the weights Volume, scores the new ones on COCO val2017 with the
same frozen eval path and GPU type as dev (`score_sealed`), and pushes `history.tsv`, `plot.png`
and `README.md` to the private `taladro-val` repo with its own deploy key.

Sealed scores are kept in the `taladro-sealed` Dict and the private repo only; nothing in this app
returns them to agents or the orchestrator, and neither calls it.
"""

from __future__ import annotations

import time

import modal

from taladro import config
from taladro.images import gpu_image

app = modal.App(config.SEALED_APP)

coco_volume = modal.Volume.from_name(config.COCO_VOLUME, version=2)
weights_volume = modal.Volume.from_name(config.WEIGHTS_VOLUME, version=2)
runs_dict = modal.Dict.from_name(config.RUNS_DICT, create_if_missing=True)
sealed_dict = modal.Dict.from_name(config.SEALED_DICT, create_if_missing=True)  # key -> metrics

watch_image = (
    modal.Image.debian_slim(python_version=config.PYTHON_VERSION)
    .apt_install("git", "openssh-client")
    .uv_pip_install("modal>=1.7.0", "certifi", "matplotlib", "python-dotenv>=1.0", "pyyaml>=6.0")
    .add_local_python_source("taladro")
)

MAX_SCORES_PER_TICK = 24  # bounds the GPU spend of one tick (about $0.025 each on a T4)
HISTORY_FIELDS = ("model", "run", "agent", "time", "status", "weights", "dev_map", "val2017_map")


def _key(model_key: str, weights_id: str) -> str:
    return f"{model_key}:sealed:{config.EVAL_GPU}:{weights_id}"


@app.function(
    image=gpu_image(),
    gpu=config.EVAL_GPU,
    cpu=config.EVAL_CPU,
    memory=config.EVAL_MEMORY_MIB,
    volumes={config.COCO_MOUNT: coco_volume, config.WEIGHTS_MOUNT: weights_volume},
    timeout=1800,
    scaledown_window=60,
)
def score_sealed(model_key: str, weights_id: str) -> dict:
    """val2017 mAP of stored weights ("base" or a weights id), cached by id."""
    from taladro import replay
    from taladro.eval_app import _val
    from taladro.weights import ensure_base

    key = _key(model_key, weights_id)
    cached = sealed_dict.get(key)
    if cached is not None:
        return cached
    ensure_base(model_key, weights_volume)
    weights_volume.reload()
    wrapper = replay.load(model_key, weights_id, device="cuda")
    t0 = time.time()
    metrics = _val(wrapper, config.MODELS[model_key], "sealed")
    metrics["val_s"] = time.time() - t0
    sealed_dict[key] = metrics
    return metrics


def _gh(path: str):
    import os

    from taladro import gitsetup

    return gitsetup._api(os.environ["GITHUB_TOKEN"], "GET", path)


def _raw(repo: str, path: str, ref: str) -> str | None:
    import base64
    import urllib.parse

    try:
        out = _gh(f"/repos/{repo}/contents/{path}?ref={urllib.parse.quote(ref, safe='')}")
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    return base64.b64decode(out["content"]).decode()


def _branches(repo: str, prefix: str) -> list[str]:
    names, page = [], 1
    while True:
        batch = _gh(f"/repos/{repo}/branches?per_page=100&page={page}")
        names += [b["name"] for b in batch if b["name"].startswith(prefix)]
        if len(batch) < 100:
            return names
        page += 1


def _full_id(prefix: str) -> str | None:
    """A results.tsv weights prefix (12 hex chars) -> the full id of its blob on the Volume."""
    from pathlib import Path

    matches = list(Path(config.WEIGHTS_MOUNT, "blobs").glob(f"{prefix}*.pt"))
    return matches[0].stem if len(matches) == 1 else None


def candidates(repo: str) -> list[dict]:
    """Kept candidates of every run on record: starting weights, kept and adopted rows."""
    import csv
    import io

    rows = []
    for run, caps in sorted(runs_dict.items()):
        model = caps.get("model")
        if model not in config.MODELS or "deadline" not in caps:  # skip test entries
            continue
        start = caps.get("parent", "base")
        rows.append(
            {
                "model": model,
                "run": run,
                "agent": "start",
                "time": "",
                "status": "start",
                "weights": start,
                "dev_map": "",
            }
        )
        for branch in _branches(repo, f"{model}/{run}/agent-"):
            agent = branch.rsplit("/", 1)[1]
            text = _raw(repo, f"exp/{model}/{run}/{agent}/results.tsv", branch)
            if not text:
                continue
            for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
                if r["status"] not in ("keep", "adopt"):
                    continue
                full = _full_id(r["child"])
                if full:
                    rows.append(
                        {
                            "model": model,
                            "run": run,
                            "agent": agent,
                            "time": r["time"],
                            "status": r["status"],
                            "weights": full,
                            "dev_map": r["dev_map"],
                        }
                    )
    return rows


def render(history: list[dict], out_dir) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({h["model"] for h in history})
    fig, axes = plt.subplots(
        len(models), 2, figsize=(12, 4.2 * len(models)), dpi=130, squeeze=False
    )
    for row, model in enumerate(models):
        hs = [h for h in history if h["model"] == model and h["val2017_map"] != ""]
        base = sealed_dict.get(_key(model, "base"))
        ax_t, ax_s = axes[row]
        kept = sorted((h for h in hs if h["status"] in ("keep", "adopt")), key=lambda h: h["time"])
        labels = sorted({f"{h['run']}/{h['agent']}" for h in kept})
        colors = {label: f"C{i % 10}" for i, label in enumerate(labels)}
        for label in labels:
            pts = [h for h in kept if f"{h['run']}/{h['agent']}" == label]
            xs = list(range(len(kept)))
            idx = [kept.index(p) for p in pts]
            ax_t.scatter(
                idx, [float(p["val2017_map"]) for p in pts], s=14, color=colors[label], label=label
            )
            ax_s.scatter(
                [float(p["dev_map"]) for p in pts],
                [float(p["val2017_map"]) for p in pts],
                s=14,
                color=colors[label],
            )
        if kept:
            best, steps = None, []
            for h in kept:
                v = float(h["val2017_map"])
                best = v if best is None else max(best, v)
                steps.append(best)
            ax_t.step(xs, steps, where="post", color="#333", linewidth=1, label="best so far")
        if base:
            b = base["metrics/mAP50-95"]
            ax_t.axhline(b, color="#888", linestyle="--", linewidth=1, label=f"base {b:.4f}")
            ax_s.axhline(b, color="#888", linestyle="--", linewidth=1)
        ax_t.set_xlabel("kept candidate (time order)")
        ax_t.set_ylabel("val2017 mAP50-95")
        ax_t.set_title(f"{model}: val2017 of every kept candidate")
        ax_t.legend(fontsize=7, frameon=False, ncol=2)
        ax_s.set_xlabel("dev mAP50-95 (train2017 slice)")
        ax_s.set_ylabel("val2017 mAP50-95")
        ax_s.set_title(f"{model}: do dev gains carry over?")
        for ax in (ax_t, ax_s):
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "plot.png")
    plt.close(fig)


def _push(history: list[dict]) -> None:
    import csv
    import os
    import subprocess
    from pathlib import Path

    ssh = Path.home() / ".ssh"
    ssh.mkdir(mode=0o700, exist_ok=True)
    (ssh / "id_ed25519").write_text(os.environ["VAL_SSH_KEY"].strip() + "\n")
    (ssh / "id_ed25519").chmod(0o600)
    hosts = subprocess.run(
        ["ssh-keyscan", "-t", "ed25519", "github.com"], capture_output=True, text=True, check=True
    ).stdout
    (ssh / "known_hosts").write_text(hosts)
    repo = Path("/tmp/val")
    subprocess.run(["rm", "-rf", str(repo)], check=True)
    subprocess.run(["git", "clone", "-q", os.environ["VAL_REPO_SSH"], str(repo)], check=True)

    with (repo / "history.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=HISTORY_FIELDS, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(history)
    render(history, repo)
    (repo / "README.md").write_text(
        "# taladro-val\n\nCOCO val2017 mAP50-95 of every kept candidate (sealed split, never"
        " shown to agents). Written by the `taladro-sealed` watcher.\n\n![val2017](plot.png)\n\n"
        f"Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Rows: {len(history)}."
        " Data: `history.tsv`.\n"
    )

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)

    git("config", "user.name", "taladro-sealed")
    git("config", "user.email", "sealed@taladro.invalid")
    git("add", "-A")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode:
        git("commit", "-q", "-m", f"val2017: {len(history)} candidates")
        git("push", "-q", "origin", "HEAD")


@app.function(
    image=watch_image,
    secrets=[
        modal.Secret.from_name(config.SECRET_GITHUB),
        modal.Secret.from_name(config.SECRET_VAL),
    ],
    volumes={config.WEIGHTS_MOUNT: weights_volume.read_only()},
    schedule=modal.Period(minutes=10),
    timeout=1800,
)
def watch() -> dict:
    import os

    from taladro import gitsetup

    repo = gitsetup.owner_repo(os.environ["GITHUB_REPO"])
    rows = candidates(repo)
    models = sorted({r["model"] for r in rows})
    todo = [(m, "base") for m in models if sealed_dict.get(_key(m, "base")) is None]
    seen = set(todo)
    for r in rows:
        pair = (r["model"], r["weights"])
        if pair not in seen and sealed_dict.get(_key(*pair)) is None:
            todo.append(pair)
            seen.add(pair)
    todo = todo[:MAX_SCORES_PER_TICK]
    for _ in score_sealed.starmap(todo, return_exceptions=True):
        pass
    history = []
    for r in rows:
        metrics = sealed_dict.get(_key(r["model"], r["weights"]))
        history.append(dict(r, val2017_map=f"{metrics['metrics/mAP50-95']:.5f}" if metrics else ""))
    _push(history)
    return {"candidates": len(rows), "scored_this_tick": len(todo)}
