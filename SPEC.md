# Taladro - SPEC

Parallel autoresearch for weight-space programming. N Codex agents run in Modal Sandboxes. Each
one edits a detector's weights (and its architecture) directly, without gradient training, and
hill-climbs a fixed metric. An improvement is a git commit, and git history is the record of
every result.

Status: plan. Nothing is implemented yet. Last updated 2026-12-14.

---

## 0. Implementation brief (for the coding agent building Taladro)

The coding agent that implements this spec has the Modal MCP server. It builds the project and
the Modal infrastructure end to end.

- **Everything is Python.** Python 3.12, managed with `uv`, with the Modal Python SDK for all
  infrastructure: images, volumes, the deployed eval app, sandbox creation and lifecycle. No shell
  scripts, no YAML pipelines, no notebooks. The in-sandbox CLIs (`taladro eval`, `taladro agents`)
  are Python entry points of the same package. The only non-Python files are the agent prompts
  (`program.md`, `orchestrator.md`, `directions/*.md`) and the run configs (`runs/*.yaml`).
- **Use the MCP/CLI for inspection, Python for setup.** The agent uses the Modal MCP/CLI to look at the
  workspace, read logs, inspect sandboxes, volumes and apps, and debug. Every resource that must
  exist is created by idempotent Python code (`taladro setup`), so that the whole stack can be
  rebuilt from the repo alone. Anything created by hand through the MCP must also exist in
  `setup.py` before the phase counts as done.
- **Secrets:** the code refers to Modal Secrets by name (`taladro-openai`, `taladro-github`,
  `taladro-modal`) and never contains their values. `taladro setup` checks that they exist. If one
  is missing, it stops and tells the user what to create. The user creates secrets, not the agent.
- **Validate small first:** follow the phases in section 6 in order, smoke-test each piece on
  coco8 before using real splits, and record the measured costs in `bench/costs.json`. Never
  estimate a cost.
- **Done means:** `uv run taladro setup` succeeds from a clean checkout, and the phase's check in
  section 6 passes.

---

## 1. Question

Can direct, non-gradient edits to pretrained detector weights improve COCO mAP50-95, and does
any gain transfer to RF100-VL?

Base models: `LibreYOLO9s` (YOLOv9-s) and `LibreRFDETRn` (RF-DETR-n), as separate runs.

The limit is Modal GPU credit. Tokens are plentiful, so the parallelism is there to widen
exploration, not to save time.

---

## 2. The loop (one agent)

Each agent follows `program.md`:

```
loop until time budget ends:
  1. pick an idea (its own, or one borrowed from another agent's branch)
  2. write edits/NNNN_<slug>.py      # deterministic: weights_in (+ calib stats) -> weights_out
  3. taladro eval                    # GPU: applies the edit to cached parent weights, scores dev
  4. append a row to results.tsv     # every attempt: keep / discard / crash
  5. if dev mAP > branch best: git commit + push   # message: "dev 0.4512 (+0.0031) bn recalib neck"
     else: git reset --hard
  6. every K attempts: git fetch, read other agents' results.tsv, and optionally
     rebase onto the global best branch
```

Diversity: each agent gets its own seed direction in `directions/agent-<k>.md` (BN/statistics
recalibration, low-rank/SVD, pruning + re-parameterization, head surgery, checkpoint merging,
attention edits, and so on). Agents re-read their direction file and `findings.md` at every
step 6, and can still read and borrow from each other through git.

---

## 2b. The orchestrator (one more Codex instance)

The orchestrator runs in its own sandbox and follows `orchestrator.md`. It wakes every T minutes
(about 60 to start) and:

1. reads every agent's `results.tsv` and commit history;
2. spots agents that are stuck (no kept commit in the last M attempts) and agents converging on
   the same idea;
3. rewrites `directions/agent-<k>.md` for those agents, or points a stuck agent at the current
   best branch;
4. updates `findings.md` with what works, what doesn't, and the global best (all agents read it);
5. spawns new agents into unexplored directions, or stops dead ones, through `taladro agents
   spawn|stop|list`.

The orchestrator only ever starts or stops agents through that CLI. The CLI enforces hard caps
from the run config (`runs/<run>.yaml`): the maximum number of agents running at once, the maximum total agents per run,
and the run's GPU-USD budget, which it tracks from eval calls. When the budget runs out, `eval_dev`
refuses new calls and the run winds down. The LLM decides where to explore. The caps decide how
much it can spend.

The orchestrator commits its decisions to a `<model>/<run>/orchestrator` branch, so every change
of direction shows up in history next to the hill-climb graph.

---

## 3. Git is the ledger

One private GitHub repo, `taladro-runs`, has one branch per agent: `<model>/<run>/agent-<k>`.

A branch contains:

```
edits/0001_bn_recalib.py ...     # the chain; replaying it from base rebuilds HEAD weights
weights.sha256                   # hash of the HEAD weights (blob on the Modal Volume)
results.tsv                      # every attempt, kept or not: commit, dev_map, delta, status, idea
```

- **Kept commits are the hill climb.** A commit exists only when the score improved, so each
  branch's history is its climb curve.
- **Reproducibility:** base + `edits/` chain + pinned image = the weights. The weights blobs live on a
  Modal Volume, keyed by hash, and never go into git.
- **`plot.py`** reads every branch and draws dev mAP against attempt number (or wall clock): one
  line per agent, plus the global frontier.

---

## 4. Rules (enforced by the eval function, not trusted to agents)

- **No backprop.** Edits run with gradients disabled, and `backward` / `autograd.grad` patched to
  raise.
- **Data:** agents may read only the calib pool (train2017 minus the dev slice), images and labels.
- **Frozen eval config:** imgsz, conf=0.001, iou=0.6, max_det=300, no TTA, no ensembles.
- **Size cap:** at most +5% params/FLOPs over the base.

| Split | Source | Seen by agents |
| --- | --- | --- |
| calib | train2017 minus dev | yes (read-only volume) |
| dev | fixed 5k slice of train2017 | scores only: the hill-climb metric |
| sealed | COCO val2017 | no: `finalize.py` only |
| rf20 / rf100 | RF100-VL | no: `finalize.py` only |

---

## 5. Components

```
pyproject.toml           # uv; entry point `taladro`
runs/<run>.yaml          # model, initial agents, caps (max running/total agents, GPU USD, hours)
prompts/
  program.md             # agent instructions
  orchestrator.md        # orchestrator instructions
src/taladro/
  cli.py                 # `taladro setup|launch|eval|agents|plot|finalize`
  setup.py               # idempotent: images, volumes, secret checks, deploy eval app, runs repo
  images.py              # named images: agent (Codex + LibreYOLO + git), eval (GPU)
  launch.py              # Sandbox.create for the orchestrator + initial agents
  agents.py              # spawn|stop|list, enforces run caps
  eval_app.py            # deployed Modal app: eval_dev (GPU, warm, dev split preloaded), budget meter
  replay.py              # applies an edit with no-backprop guards, hashes weights
  data.py                # builds calib/dev/sealed splits on the Volume (once)
  plot.py                # hill-climb graph from git
  finalize.py            # sealed val2017 on frontier commits, RF20 short fine-tune on the top few
tests/                   # unit tests for replay guards, caps, results.tsv parsing
```

Local entry points: `uv run taladro setup`, `uv run taladro launch runs/yolo9s-001.yaml`,
`uv run taladro plot`, `uv run taladro finalize`. Inside sandboxes, the same package provides
`taladro eval` and `taladro agents`.

- **Agent sandbox:** a CPU sandbox built from a named image (Codex, LibreYOLO, git). It gets
  three secrets: `OPENAI_API_KEY`, a GitHub token scoped to `taladro-runs`, and a Modal token so
  it can call `eval_dev`. Codex runs non-interactively (`codex exec`), wrapped so that it restarts
  until the time budget ends. A sandbox lives at most 24h, so longer runs resume from the branch.
- **`eval_dev`:** one deployed GPU function shared by all agents. It loads the parent weights by
  hash, applies the new edit, saves the child by hash, and scores dev. Agents don't keep a GPU
  while they think. The simpler alternative is one GPU per sandbox, which pays for idle GPU time.
- **`finalize.py`:** run by you, never by agents. The sealed and RF numbers are the reported results.

---

## 6. Phases

0. **Measure.** Prepare the splits. Score the baseline for both models on dev and val2017, and
   check the val2017 mAP against the published LibreYOLO numbers. Measure the GPU-seconds and USD per
   dev eval on each GPU type and pick the cheapest. Check that the same weights always give the same mAP.
1. **One agent, one hour,** on YOLOv9-s. Check commits, `results.tsv`, the rules and `plot.py` end to end.
2. **Orchestrator + 2 agents, short run.** Check the redirects, `findings.md`, spawn/stop, and
   that the caps actually block once the budget is exhausted.
3. **N agents** on both models. Scale only the caps in the run config.
4. **Finalize:** val2017 on the frontier, RF20 on the top few, the full RF100-VL on the best.

---

## 7. Open items

- N agents and hours for each run, from the GPU budget and the Phase 0 cost per eval.
- The Codex model and reasoning level.
- The RF20 recipe: LibreYOLO's published RF100-VL configs with fewer epochs.
