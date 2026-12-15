# Taladro - SPEC

Parallel autoresearch for weight-space programming. N Codex agents run in Modal Sandboxes. Each
one edits a detector's weights (and its architecture) directly, without gradient training, and
hill-climbs a fixed metric. An improvement is a git commit, and git history is the record of
every result.

Status: Phases 0-2 done, Phase 3 first run (p3, YOLOv9-s) done; Modal budget exhausted. Last updated 2026-12-15.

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
- **Secrets:** see section 0b. The code refers to Modal Secrets by name and never contains their
  values. `taladro setup` builds them from the local `.env`. It never prints, logs or commits a
  value.
- **Validate small first:** follow the phases in section 6 in order, smoke-test each piece on
  coco8 before using real splits, and record the measured costs in `bench/costs.json`. Never
  estimate a cost.
- **Done means:** `uv run taladro setup` succeeds from a clean checkout, and the phase's check in
  section 6 passes.

---

## 0b. Configuration (`.env`)

The user fills in `.env` at the repo root. It is gitignored and is the single source of
configuration values.

| Variable | Purpose | Modal Secret |
| --- | --- | --- |
| `OPENAI_API_KEY` | Codex authentication (agents and orchestrator) | `taladro-openai` |
| `CODEX_MODEL` | model slug passed to `codex exec -m` | `taladro-openai` |
| `GITHUB_REPO` | URL of this repo: harness and experiments together (section 3) | `taladro-git-agent`, `taladro-github` |
| `GITHUB_TOKEN` | fine-grained PAT on `GITHUB_REPO` (Administration + Contents + Pull requests write). Used by `taladro setup` (deploy keys, `master` ruleset) and by the deployed control app's `merge` (the only write path to `master`, section 3). It never enters a sandbox. | `taladro-github` (mounted only by `taladro-control`) |
| `ROBOFLOW_API_KEY` | RF20-VL / RF100-VL download only (section 4b) | `taladro-roboflow` |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Modal token the sandboxes use to call `eval_dev` | `taladro-modal` |

- **Reasoning effort:** Codex runs at its default reasoning effort. Taladro passes no override.
  If an override is added later, it goes in `.env` as `CODEX_REASONING_EFFORT` and is unset by default.
- **Secret creation:** `taladro setup` loads `.env` and creates or updates each Modal Secret
  (`modal.Secret.from_dict`, idempotent). It reports any missing variable and stops. It does not
  ask for values.
- **Modal token for sandboxes:** agents call `eval_dev` with the Modal token from `.env`.
  `taladro setup` stores it as `taladro-modal` and checks that it can look up the deployed eval app.
  **Trust decision (user, 2026-12-15):** the token cannot be scoped down on this account, and the
  user trusts the agents. It is a full workspace token, so an agent could in principle start its own
  Modal jobs (getting around the GPU-USD cap that only `eval_dev` enforces) or reach sealed data.
  The rules against both are instructions in `prompts/program.md`, not technical barriers. Watch
  spend with `modal billing summary`.
- **Git credentials:** `taladro setup` generates the agent SSH deploy key (write access), registers
  it on `GITHUB_REPO` with the PAT, stores the private key as the `taladro-git-agent` Modal Secret,
  and creates the `master` ruleset (section 3). If they already exist, setup leaves them as they
  are. The orchestrator pushes its own branch with the same agent key and reaches `master` only
  through `control.merge` (section 3).
- **Secret scope:** agent sandboxes get `taladro-openai`, `taladro-git-agent` and `taladro-modal`.
  The orchestrator gets the same three. `taladro-github` (the PAT) is mounted only by the deployed
  `taladro-control` app. Under the trust model above, a sandbox's workspace-wide Modal token could
  in principle deploy its own function with that Secret; that is accepted with the rest.
  `taladro-roboflow` is attached only to `finalize` / `data` functions, never to agents.

---

## 1. Question

Can direct, non-gradient edits to pretrained detector weights improve COCO mAP50-95, and does
any gain transfer to RF100-VL?

Base models: `LibreYOLO9s` (YOLOv9-s) and `LibreRFDETRn` (RF-DETR-n), as separate runs.

The limit is Modal GPU credit. Tokens are plentiful, so the parallelism is there to widen
exploration, not to save time.

**Hardware and budget (user constraint, 2026-12-14):** $30 of Modal credit in total. Validations
(dev/sealed evals, `eval_dev`) run only on T4 or L4. RF20 fine-tunes run on T4 too: measured 2026-12-15, an L40S sat about 80% idle on the data loader and cost about 20% more per fine-tune. Every Taladro
resource lives in the `taladro` Modal environment.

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
  6. every K attempts: git fetch, merge master into own branch (new directions, findings,
     merged winners), read other agents' results, and optionally adopt the global best chain
```

Diversity: each agent gets its own seed direction in `directions/agent-<k>.md` (BN/statistics
recalibration, low-rank/SVD, pruning + re-parameterization, head surgery, checkpoint merging,
attention edits, and so on). These files and `findings.md` live on `master`. Agents pick them up by
merging `master` at step 6, and can still read and borrow from each other's branches through git.
Agents never push to `master`.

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

The orchestrator lives on `master` and is the only writer to it. It commits its decisions
(directions, `findings.md`) to `master`, and when the global best improves it merges that agent's
branch into `master`. `master` therefore always holds the harness, the current orchestrator state and
the merged winners. Every change of direction shows up in history next to the hill-climb graph.

---

## 3. Git is the ledger

Harness and experiments live in one repo (`GITHUB_REPO`, this repo). `master` belongs to the
orchestrator (section 2b), and each agent has its own branch, `<model>/<run>/agent-<k>`.

- **Write access to `master`:** a repository ruleset (`taladro-master`) on `master` blocks direct
  pushes, force-pushes and deletion for everyone. The repo admin (you) bypasses it only by merging a
  pull request. Measured 2026-12-15: with the admin bypass in "always" mode, the agent deploy key
  could push to `master`, because a deploy key on a personal repo acts with the owner's admin role.
  In "pull_request" mode the agent key's push is rejected, and deploy keys cannot open pull
  requests. A ruleset bypass for deploy keys would cover every deploy key, so the orchestrator
  reaches `master` through the deployed control app instead (Phase 2, built 2026-12-15):
  `control.merge(run, branch)` opens a pull request from a branch of the run and merges it with the
  PAT, after checking that the diff touches only paths that branch owns (an agent branch: its
  `agent-<k>/`; the orchestrator branch: `directions/`, `findings.md`, `BEST`, `orchestrator/`).
  Harness code therefore never reaches `master` from a sandbox.
- **Conflict-free merges:** experiment files are namespaced, so merging many agents into `master`
  never conflicts, and runs of different models live side by side:
  `exp/<model>/<run>/agent-<k>/` holds that agent's `edits/`, `results.tsv` and `weights.sha256`;
  `exp/<model>/<run>/directions/`, `findings.md` and `BEST` (the agent and commit with the global
  best) are written only by the orchestrator. An agent writes only inside its own `agent-<k>/`. To
  adopt another chain, it records the source in `agent-<k>/PARENT` (agent and commit) and continues
  from there, so replay walks PARENT links back to the base.
- **Eval rules don't depend on git:** `eval_dev` runs from the deployed app, never from the
  repo, so an agent that edits harness code on its branch cannot change how it is scored.

An agent branch adds, under `exp/<model>/<run>/agent-<k>/`:

```
edits/0001_bn_recalib.py ...     # the chain; replaying it from base (or PARENT) rebuilds HEAD weights
PARENT                           # optional: agent + commit this chain continues from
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

## 3b. Live val2017 scoreboard (user decision, 2026-12-14)

You see COCO val2017 for every kept candidate and every merge, and agents and the orchestrator stay blind to it.

- **Candidate log:** every `eval_dev` call already saves the child weights by hash. It also appends
  one row to a log on the Volume: weights hash, parent hash, model, agent, dev mAP, GPU-seconds.
  The same log feeds the orchestrator's budget tracking. Whether a candidate was kept is only known
  after the agent commits, so the watcher reads it from git: a kept candidate is a hash that appears
  in `weights.sha256` in some commit on an agent branch (the watcher has its own read-only key to
  `GITHUB_REPO`).
- **Scope (user decision, 2026-12-15): every kept commit,** that is every candidate whose dev mAP
  beat its branch best (step 5 of the loop), plus every `BEST` change on `master`. Discarded
  attempts are not scored. Measured cost: one val2017 eval is about the same as one dev eval (5,000
  images each), about $0.025 for YOLOv9-s and $0.031 for RF-DETR-n on a T4.
- **Watcher:** a scheduled Modal function (`taladro-sealed` app) reads the log every few minutes,
  loads each new kept hash from the weights Volume, scores val2017 with the same frozen eval path
  and GPU type as dev, appends to `history.tsv` and renders `plot.png` with two panels:
  1. val2017 mAP over time, one dot per kept candidate coloured by agent, a step line for the
     `master` best, and the base model as the reference line (one panel per model);
  2. dev mAP vs val2017 mAP, one point per kept candidate, which shows whether dev gains (dev is a
     train2017 slice) carry over to val2017.
- **Destination:** a separate private repo (`taladro-val`). It holds only the scoreboard
  (`history.tsv`, `plot.png`, a `README.md` that embeds the plot). The watcher writes it with its own
  deploy key, and no agent or orchestrator key can read it. A branch of `GITHUB_REPO` is not enough,
  because the agent deploy key can read every branch.
- **Isolation:** by trust, not by access control (section 0b): the sandboxes' Modal token is
  workspace-wide, and the sealed split sits on the same COCO Volume that sandboxes mount for calib.
  Agents are told never to read it, and nothing returns sealed scores to them.
- **Status (2026-12-15): built and deployed** (`src/taladro/sealed_app.py`, `taladro-sealed`,
  every 10 min, at most 24 val2017 scores per tick). Kept candidates are read from each agent
  branch's `results.tsv` (`keep` and `adopt` rows, plus each run's starting weights) through the
  GitHub API; `taladro-val` and its deploy key are created by `taladro setup` with your `gh` login
  (the PAT is scoped to `GITHUB_REPO`). Sealed numbers never go into this repo: agents read it.
- `master`'s README carries the dev hill-climb plot. val2017 appears there only when you choose to
  publish a milestone.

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

## 4b. RF20 / RF100-VL recipe (finalize only)

Built on LibreYOLO's public harness,
[`vision-analysis-benchmark`](https://github.com/LibreYOLO/vision-analysis-benchmark) (`va-bench`),
pinned as a git dependency at commit `25c39d6e275722b9c598ba43140f25bb13df777b`. Training uses
gradients. This is allowed because it is the measurement, not the edit, and it runs only from
`finalize.py`.

**Datasets.** `va-bench rf100vl --download --subset rf20vl` (RF20-VL as defined by the `rf100vl`
package) and later `--subset rf100vl`, run once in a Modal function into a `taladro-rf100vl`
Volume. `versions.json`, the harness's version lock, is kept and its hash is recorded with every result.

**Protocol skeleton (upstream, unchanged).** Train on `train`, select the best `valid` AP50:95 using EMA
weights, score `test` once with pycocotools at `maxDets=500`, and report the unweighted mean
across datasets. Effective batch 16, seed 0, no early stopping, and one pinned recipe per family
with no per-dataset tuning.

**Family recipes (upstream `va_bench/recipes/rf100vl/`).**

| | YOLOv9-s (`yolov9.json`) | RF-DETR-n (`rfdetr.json`) |
| --- | --- | --- |
| imgsz | 640 | 384 |
| optimizer | SGD, lr0 0.01, momentum 0.937, nesterov, wd 5e-4 | AdamW, lr0 1e-4, wd 1e-4, backbone lr x0.1 |
| schedule | linear, warmup 5 ep, min_lr_ratio 0.05 | step, lr_drop 100, no warmup |
| augmentation | mosaic 1.0, mixup 0.5, HSV, flip, affine; aug off for last 15 ep | flip, multi-scale, crop/resize 0.5 |
| physical batch | 16 | 4 (2 on dense datasets) |
| EMA decay | 0.9998 | 0.993 |

**RF20-short (Taladro's tier, for finalists).** The full RF100-VL protocol on the RF20-VL datasets,
with fewer epochs. Taladro ships derived recipes in `recipes/rf20-short/{yolov9,rfdetr}.json` and
passes them with `--recipe`. The upstream `--smoke-epochs` flag is not enough on its own: it leaves
YOLOv9's 5 warmup and 15 no-aug epochs fixed, so a run under 20 epochs would never use
augmentation. The derived recipe sets `epochs = E` and scales `warmup_epochs` and `no_aug_epochs`
by `E/100` (rounded, minimum 1). Everything else is unchanged. E is chosen in Phase 0 from the
measured cost per fine-tune (open item).

**Starting from edited weights.** The harness always loads the registry COCO checkpoint
(`spec.weight_file`). `finalize.py` wraps the harness: it reuses its `build_train_kwargs`,
data and eval code, but constructs `LibreYOLO(<edited checkpoint>)`. So `replay.py` must emit a
standard LibreYOLO `.pt` that `LibreYOLO()` can load, including any architecture change within the size cap.

**Pairing.** Every finalist is compared against the unedited base run through the same pipeline:
same recipe, datasets, version lock, seed, GPU type and harness commit. Report the per-dataset
delta and the mean delta. Upstream warns that single-seed differences are not established, so Phase 0
runs the baseline under two seeds to measure seed noise. A finalist's gain counts only if it
exceeds that noise.

**Full RF100-VL (champion only).** The unmodified upstream recipe (100 epochs) for the champion
and for the base, both run by Taladro. The published numbers are only a sanity check:
RF-DETR-N 57.4. The published YOLOv9-S 55.9 predates LibreYOLO's YOLOv9 training fixes (PGI,
letterbox, label cap), so it is not a valid baseline.

---

**Scope decision (2026-12-14, budget):** RF20 / RF100-VL transfer is measured for YOLOv9-s only
for now. RF-DETR-n is still searched and promoted on COCO (dev, sealed val2017), but its RF20
baselines and finalists are deferred until it shows a sealed val2017 gain worth paying to confirm.
Phase 0 measured RF-DETR-n fine-tunes at about 8x the cost of YOLOv9-s per epoch (physical batch 4,
per-epoch validation): see `bench/costs.json`. The full RF100-VL run is out of scope until a YOLO
result justifies it.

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
  control.py             # deployed: spawn|stop|agents (run caps) and merge (only path to master)
  orchestrator.py        # in-sandbox: report|publish|promote
  agent.py, boot.py      # in-sandbox: eval|status|weights|news|adopt; Codex restart loop
  eval_app.py            # deployed Modal app: eval_dev (GPU, warm, dev split preloaded), budget meter
  replay.py              # applies an edit with no-backprop guards, hashes weights
  data.py                # builds calib/dev/sealed splits on the Volume (once)
  plot.py                # hill-climb graph from git
  finalize.py            # sealed val2017 on frontier commits, RF20-short on the top few (section 4b)
recipes/rf20-short/      # derived va-bench recipes: yolov9.json, rfdetr.json
tests/                   # unit tests for replay guards, caps, results.tsv parsing
```

Local entry points: `uv run taladro setup`, `uv run taladro launch runs/yolo9s-001.yaml`,
`uv run taladro plot`, `uv run taladro finalize`. Inside sandboxes, the same package provides
`taladro eval` and `taladro agents`.

- **Agent sandbox:** a CPU sandbox built from a named image (Codex, LibreYOLO, git). It gets
  the `taladro-openai`, `taladro-git-agent` and `taladro-modal` secrets (section 0b), clones
  `GITHUB_REPO` over SSH with the agent deploy key, and calls `eval_dev` with the Modal token. Codex runs
  non-interactively (`codex exec -m "$CODEX_MODEL"`, default reasoning effort), wrapped so that it
  restarts until the time budget ends. A sandbox lives at most 24h, so longer runs resume from the branch.
- **`eval_dev`:** one deployed GPU function shared by all agents. It loads the parent weights by
  hash, applies the new edit, saves the child by hash, and scores dev. Agents don't keep a GPU
  while they think. The simpler alternative is one GPU per sandbox, which pays for idle GPU time.
- **`finalize.py`:** run by you, never by agents. The sealed and RF numbers are the reported results.

---

## 6. Phases

0. **Measure.** Prepare the splits. Score the baseline for both models on dev and val2017, and
   check the val2017 mAP against the published LibreYOLO numbers. Measure the GPU-seconds and USD per
   dev eval on each GPU type and pick the cheapest. Check that the same weights always give the same mAP.
   Download RF20-VL. Run the RF20-short baseline for both models under seeds 0 and 1: this gives
   the cost per fine-tune (which sets E) and the seed noise floor.
   **Status (2026-12-15): done, except the RF20-short baselines, which are deferred** (user
   decision). On a T4, 2 seeds at E=10 project to about $19 of the remaining ~$24. They run, for
   YOLOv9-s only, once a YOLO edit shows a sealed val2017 gain: `taladro rf20 recipes --epochs E`,
   then `taladro bench rf20-baseline --models yolo9s --seeds 0 1`. The fine-tune cost was measured
   (`bench/costs.json`, `rf20_finetune`).
1. **One agent, one hour,** on YOLOv9-s. Check commits, `results.tsv`, the rules and `plot.py` end to end.
   Check that a push to `master` with the agent key is rejected and that `control.merge` goes through.
   **Status (2026-12-15): done.** The agent's kept commits and `results.tsv` land on its branch,
   its push to `master` is rejected.
2. **Orchestrator + 2 agents, short run.** Check the redirects, `findings.md`, spawn/stop, and
   that the caps actually block once the budget is exhausted. Built: `control.py` (deployed
   `spawn|stop|agents|merge`, caps from `runs/<run>.yaml`: `usd_cap`, `max_running`, `max_total`,
   `hours`, `wake_minutes`), `orchestrator.py` (`taladro report|publish|promote`), agent-side
   `taladro news|adopt`, `prompts/orchestrator.md`. Validation run: `runs/yolo9s-p2.yaml`.
   **Status (2026-12-15): done.** p2 (orchestrator + 2 agents, 45 min, $0.60 GPU cap): the
   orchestrator published findings and directions, spawned agent-2 into a new direction (neck),
   redirected all agents after each round, and promoted the leader twice (BEST agent-2@1f937d7,
   dev 0.56739 vs base 0.56664). `eval_dev` refused calls once spend passed the cap (in-flight
   evals overshoot it slightly: $0.611), `spawn` refused past the cap and near the deadline, and
   `stop` terminated an agent. Fix found on the way: a run pins its image by id, which drops local
   mounts, so the agent image copies the package in (`add_local_python_source(copy=True)`).
3. **N agents** on both models. Scale only the caps in the run config.
   First: `runs/yolo9s-p3.yaml` (YOLOv9-s, up to 6 agents at once, 3 h, $8 GPU cap), starting
   from p2's final BEST (agent-0@5216c04, dev 0.56762) through the run config's `parent`.
   **Status (2026-12-15): done.** BEST agent-4@b309a0d, dev 0.56855 (base 0.56664, +0.0019),
   $8.03 metered GPU; 7 agents over the run, 5 BEST promotions, one stuck agent stopped and
   replaced. Two restarts on the way: p3 first started from an older BEST, then resumed branches
   whose baseline came from other weights (fixed: the branch best counts only rows since the latest
   baseline). Agents were stopped once the cap was reached, about 45 min before the deadline.
   **Cost finding:** the Modal bill for the deployed apps during Phases 1-3 and the watcher was
   $22.73, against about $11.6 metered by `eval_dev` and the watcher plus about $3.6 of agent CPU
   sandboxes at list rates. The rest (about $7.5) is GPU container start-up and scale-down time
   that `usd_cap` does not meter, which grows with concurrent agents. Total Modal spend reached
   $32.36 against the $30 budget ($1.05 billed beyond credits). The watcher (`taladro-sealed`) was
   stopped afterwards; redeploy it with `modal deploy -m taladro.sealed_app`. Before another run:
   meter whole-container GPU time (or set usd_cap at about half of the intended spend).
4. **Finalize:** val2017 on the frontier, RF20 on the top few, the full RF100-VL on the best.

---

## 7. Open items

- N agents and hours for each run, from the GPU budget and the Phase 0 cost per eval.
- E, the RF20-short epoch count, from the Phase 0 cost per fine-tune.
- Add `ROBOFLOW_API_KEY` to `.env` before Phase 0's RF20-VL download.

Resolved: the Codex model is `CODEX_MODEL` from `.env`, at default reasoning effort. The RF20 recipe is
in section 4b.
