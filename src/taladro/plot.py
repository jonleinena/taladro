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
