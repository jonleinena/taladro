"""`taladro` command line."""

from __future__ import annotations

import argparse
import json
import os
import sys

from taladro import config


def cmd_setup(_: argparse.Namespace) -> int:
    from taladro import setup

    return setup.run()


def cmd_data(args: argparse.Namespace) -> int:
    import modal

    from taladro import data

    with modal.enable_output(), data.app.run():
        if args.what == "coco":
            data.prepare_coco.remote()
        else:
            data.download_rf.remote(args.subset)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    import modal

    if args.gpu not in config.EVAL_GPUS:
        print(f"eval GPUs are limited to {config.EVAL_GPUS}")
        return 2
    evaluator = modal.Cls.from_name(config.EVAL_APP, "Evaluator").with_options(gpu=args.gpu)
    payload = evaluator().score.remote(args.model, args.split, batch=args.batch)
    print(json.dumps(json.loads(payload), indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from taladro import bench

    if args.what == "smoke":
        bench.smoke()
    elif args.what == "eval":
        bench.eval_costs(repeats=args.repeats)
    elif args.what == "baselines":
        bench.baselines(args.gpu)
    elif args.what == "rf20-cost":
        bench.rf20_cost(args.models, args.datasets, epochs=args.epochs, gpu=args.train_gpu)
    elif args.what == "rf20-baseline":
        for model_key in [m for m in args.models if m in config.RF20_MODELS]:
            bench.rf20_baseline(model_key, args.seeds, args.datasets or None)
    return 0


def cmd_rf20(args: argparse.Namespace) -> int:
    import modal

    from taladro import rf20

    with modal.enable_output(), rf20.app.run():
        if args.what == "facts":
            print(json.dumps(rf20.dataset_facts.remote(), indent=2))
        elif args.what == "pack":
            print(json.dumps(rf20.pack.remote(), indent=2))
        elif args.what == "recipes":
            upstream = rf20.fetch_upstream_recipes.remote()
            rf20.RECIPES_DIR.mkdir(parents=True, exist_ok=True)
            for family, recipe in upstream.items():
                derived = rf20.derive_recipe(recipe, epochs=args.epochs, seed=0)
                path = rf20.RECIPES_DIR / f"{family}.json"
                path.write_text(json.dumps(derived, indent=2) + "\n")
                print(f"wrote {path}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from taladro import plot

    print(f"wrote {plot.baseline_val2017()}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="taladro")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="create Modal secrets, volumes and deploy the eval app")

    p = sub.add_parser("data", help="build COCO splits or download RF20-VL")
    p.add_argument("what", choices=["coco", "rf"])
    p.add_argument("--subset", default="rf20vl", choices=["rf20vl", "rf100vl"])

    p = sub.add_parser("score", help="score base weights on a split (deployed eval app)")
    p.add_argument("model", choices=sorted(config.MODELS))
    p.add_argument("--split", default="smoke", choices=config.SPLITS)
    p.add_argument("--gpu", default=config.EVAL_GPU)
    p.add_argument("--batch", type=int, default=32)

    p = sub.add_parser("bench", help="Phase 0 measurements, written to bench/*.json")
    p.add_argument("what", choices=["smoke", "eval", "baselines", "rf20-cost", "rf20-baseline"])
    p.add_argument("--gpu", default=config.EVAL_GPU, choices=config.EVAL_GPUS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--models", nargs="+", default=sorted(config.MODELS))
    p.add_argument("--datasets", nargs="+", default=[])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--train-gpu", default=config.TRAIN_GPU, choices=["T4", "L4", "L40S"])

    p = sub.add_parser("rf20", help="RF20-VL helpers")
    p.add_argument("what", choices=["facts", "pack", "recipes"])
    p.add_argument("--epochs", type=int, default=1, help="E for `recipes`")

    p = sub.add_parser("plot", help="render plots from bench/*.json")
    p.add_argument("what", choices=["baselines"])

    args = parser.parse_args(argv)
    # Pin the Modal environment before any modal import, for this process and its children.
    os.environ["MODAL_ENVIRONMENT"] = config.MODAL_ENVIRONMENT
    handlers = {
        "setup": cmd_setup,
        "data": cmd_data,
        "score": cmd_score,
        "bench": cmd_bench,
        "rf20": cmd_rf20,
        "plot": cmd_plot,
    }
    handler = handlers[args.command]
    sys.exit(handler(args))
