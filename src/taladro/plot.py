"""Plots rendered from bench/*.json: Phase 0 val2017 baselines vs published LibreYOLO numbers."""

from __future__ import annotations

import json

from taladro import config

PLOTS_DIR = config.REPO_ROOT / "bench" / "plots"


def baseline_val2017(out=PLOTS_DIR / "val2017_baseline.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coco = json.loads((config.REPO_ROOT / "bench" / "baselines.json").read_text())["coco"]
    models = sorted(config.MODELS)
    measured = [coco[m]["sealed_mAP"] for m in models]
    published = [config.MODELS[m].published_val2017_map for m in models]
    labels = [config.MODELS[m].key for m in models]

    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    x = range(len(models))
    w = 0.38
    bars_p = ax.bar(
        [i - w / 2 for i in x], published, w, label="published (LibreYOLO)", color="#9aa5b1"
    )
    bars_m = ax.bar(
        [i + w / 2 for i in x], measured, w, label="measured (taladro, T4)", color="#2f6fb0"
    )
    for bars in (bars_p, bars_m):
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("COCO val2017 mAP50-95")
    ax.set_ylim(0.40, 0.52)
    ax.set_title("Phase 0 baselines: unedited base weights")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _run_rows(model: str, run: str, repo=config.REPO_ROOT) -> dict[str, list[dict]]:
    """results.tsv of every agent branch of a run, read from origin through git (no checkout)."""
    import csv
    import io
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout

    git("fetch", "-q", "origin", f"+refs/heads/{model}/{run}/*:refs/remotes/origin/{model}/{run}/*")
    refs = git("for-each-ref", "--format=%(refname:short)", f"refs/remotes/origin/{model}/{run}/")
    out = {}
    for ref in refs.split():
        agent = ref.rsplit("/", 1)[1]
        if not agent.startswith("agent-"):
            continue
        try:
            text = git("show", f"{ref}:exp/{model}/{run}/{agent}/results.tsv")
        except subprocess.CalledProcessError:
            continue
        out[agent] = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    return out


def hill_climb(model: str, run: str):
    """Dev mAP per attempt for each agent (dots), its running best (line), the base (dashed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not run:
        raise SystemExit("plot run needs --run")
    rows = _run_rows(model, run)
    if not rows:
        raise SystemExit(f"no results.tsv on origin/{model}/{run}/agent-*")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    base = None
    for i, (agent, agent_rows) in enumerate(sorted(rows.items())):
        color = f"C{i}"
        scored = [r for r in agent_rows if r["dev_map"]]
        base = base or next(
            (float(r["dev_map"]) for r in scored if r["status"] == "baseline"), None
        )
        attempts = [r for r in scored if r["status"] != "baseline"]
        xs = list(range(1, len(attempts) + 1))
        ys = [float(r["dev_map"]) for r in attempts]
        kept = [(x, y) for x, y, r in zip(xs, ys, attempts, strict=True) if r["status"] == "keep"]
        ax.scatter(xs, ys, s=10, color=color, alpha=0.35, linewidths=0)
        best, steps = base, []
        for y in ys:
            best = y if best is None else max(best, y)
            steps.append(best)
        ax.step(xs, steps, where="post", color=color, label=f"{agent} ({len(kept)} kept)")
    model_base = json.loads((config.REPO_ROOT / "bench" / "baselines.json").read_text())["coco"][
        model
    ]["dev_mAP"]
    ax.axhline(
        model_base, color="#888", linestyle=":", linewidth=1, label=f"base model {model_base:.4f}"
    )
    if base is not None and abs(base - model_base) > 1e-6:
        ax.axhline(base, color="#888", linestyle="--", linewidth=1, label=f"run start {base:.4f}")
    all_y = [float(r["dev_map"]) for rs in rows.values() for r in rs if r["dev_map"]]
    top = max(all_y)
    low = min(model_base, base if base is not None else model_base)
    span = max(top - low, 0.001)
    ax.set_ylim(low - 0.6 * span, top + 0.25 * span)
    ax.set_xlabel("attempt")
    ax.set_ylabel("dev mAP50-95")
    ax.set_title(f"{model} / {run}: dev hill climb")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = config.REPO_ROOT / "exp" / model / run / "hillclimb.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
