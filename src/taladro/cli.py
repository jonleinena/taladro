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

    if args.what == "baselines":
        print(f"wrote {plot.baseline_val2017()}")
    else:
        print(f"wrote {plot.hill_climb(args.model, args.run)}")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    from pathlib import Path

    from taladro import launch

    launch.launch(Path(args.config))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """In-sandbox: score one edit (or the parent with --parent) and keep or discard it."""
    from pathlib import Path

    from taladro import agent

    env = agent.AgentEnv.from_environ()
    if args.parent:
        result = agent.baseline(env)
    else:
        if not args.edit:
            raise SystemExit("usage: taladro eval <edits/NNNN_slug.py> [--smoke] | --parent")
        result = agent.evaluate(env, Path(args.edit), split="smoke" if args.smoke else "dev")
    result.pop("metrics", None)
    print(json.dumps(result, indent=2, default=str))
    return 1 if "error" in result else 0


def cmd_status(_: argparse.Namespace) -> int:
    from taladro import agent

    print(json.dumps(agent.status(agent.AgentEnv.from_environ()), indent=2))
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    from taladro import agent

    print(agent.weights_path(agent.AgentEnv.from_environ(), args.id))
    return 0


def cmd_news(_: argparse.Namespace) -> int:
    from taladro import agent

    print(agent.news(agent.AgentEnv.from_environ()))
    return 0


def cmd_adopt(args: argparse.Namespace) -> int:
    from taladro import agent

    print(json.dumps(agent.adopt(agent.AgentEnv.from_environ(), args.agent), indent=2))
    return 0


def _env_or_run(args: argparse.Namespace):
    """In a sandbox the run comes from TALADRO_*; locally from --run (read-only commands)."""
    from taladro import agent

    if "TALADRO_RUN" in os.environ:
        return agent.AgentEnv.from_environ()
    if not getattr(args, "run", None):
        raise SystemExit("outside a sandbox, pass --run")
    import modal

    caps = modal.Dict.from_name(config.RUNS_DICT).get(args.run)
    if caps is None:
        raise SystemExit(f"unknown run {args.run}")
    return agent.AgentEnv(
        run=args.run,
        model=caps["model"],
        agent=config.ORCHESTRATOR,
        repo=config.REPO_ROOT,
        deadline=caps["deadline"],
    )


def _print(result: dict) -> int:
    print(json.dumps(result, indent=2, default=str))
    return 1 if isinstance(result, dict) and "error" in result else 0


def cmd_report(args: argparse.Namespace) -> int:
    from taladro import orchestrator

    return _print(orchestrator.report(_env_or_run(args)))


def cmd_agents(args: argparse.Namespace) -> int:
    import modal

    env = _env_or_run(args)
    if args.action == "list":
        return _print(modal.Function.from_name(config.CONTROL_APP, "agents").remote(env.run))
    if not args.name:
        raise SystemExit(f"taladro agents {args.action} <agent-k>")
    fn = modal.Function.from_name(config.CONTROL_APP, args.action)
    return _print(fn.remote(env.run, args.name))


def cmd_publish(args: argparse.Namespace) -> int:
    from taladro import agent, orchestrator

    return _print(orchestrator.publish(agent.AgentEnv.from_environ(), args.message))


def cmd_promote(args: argparse.Namespace) -> int:
    from taladro import agent, orchestrator

    return _print(orchestrator.promote(agent.AgentEnv.from_environ(), args.agent))


def _ca_bundle() -> None:
    """python.org macOS builds ship without CA certificates; sandbox I/O then fails TLS checks."""
    try:
        import certifi
    except ImportError:
        return
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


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

    p = sub.add_parser("plot", help="baselines (bench/*.json) or a run's dev hill climb (git)")
    p.add_argument("what", choices=["baselines", "run"])
    p.add_argument("--model", default="yolo9s", choices=sorted(config.MODELS))
    p.add_argument("--run", help="run name, for `plot run`")

    p = sub.add_parser("launch", help="start a run (agents + orchestrator) from runs/<run>.yaml")
    p.add_argument("config")

    p = sub.add_parser("eval", help="(sandbox) score an edit; keep + commit, or discard")
    p.add_argument("edit", nargs="?")
    p.add_argument("--smoke", action="store_true", help="8-image check that the edit runs")
    p.add_argument("--parent", action="store_true", help="score the current parent weights")

    sub.add_parser("status", help="(sandbox) branch best, attempts, budget, minutes left")

    p = sub.add_parser("weights", help="(sandbox) local path of the parent (or --id) weights")
    p.add_argument("--id")

    sub.add_parser("news", help="(agent) your direction, findings.md and BEST from master")
    p = sub.add_parser("adopt", help="(agent) continue from another agent's better chain")
    p.add_argument("agent")

    p = sub.add_parser("report", help="every agent's climb, sandboxes, budget, BEST")
    p.add_argument("--run", help="outside a sandbox")
    p = sub.add_parser("agents", help="list, spawn or stop a run's agents (caps enforced)")
    p.add_argument("action", choices=["list", "spawn", "stop"])
    p.add_argument("name", nargs="?", help="agent-<k>")
    p.add_argument("--run", help="outside a sandbox")
    p = sub.add_parser("publish", help="(orchestrator) merge directions/findings/BEST to master")
    p.add_argument("-m", "--message", required=True)
    p = sub.add_parser("promote", help="(orchestrator) merge an agent's branch, update BEST")
    p.add_argument("agent")

    args = parser.parse_args(argv)
    # Pin the Modal environment before any modal import, for this process and its children.
    os.environ["MODAL_ENVIRONMENT"] = config.MODAL_ENVIRONMENT
    _ca_bundle()
    handlers = {
        "setup": cmd_setup,
        "data": cmd_data,
        "score": cmd_score,
        "bench": cmd_bench,
        "rf20": cmd_rf20,
        "plot": cmd_plot,
        "launch": cmd_launch,
        "eval": cmd_eval,
        "status": cmd_status,
        "weights": cmd_weights,
        "news": cmd_news,
        "adopt": cmd_adopt,
        "report": cmd_report,
        "agents": cmd_agents,
        "publish": cmd_publish,
        "promote": cmd_promote,
    }
    handler = handlers[args.command]
    sys.exit(handler(args))


if __name__ == "__main__":
    main()
