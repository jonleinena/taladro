# Taladro

![A cat drilling another cat's brain](https://media1.tenor.com/m/Gn7IJq_f50YAAAAd/cat-fixing-brain-cat-drilling.gif)

*Taladro* is Spanish for "drill". An LLM agent drilling into the "brain" of another AI is the
meme for weight-space programming, and this project is that meme taken literally.

Parallel autoresearch for weight-space programming. N Codex agents run in Modal Sandboxes. Each
one edits a detector's weights (and its architecture) directly, without gradient training, and
hill-climbs a fixed metric. An improvement is a git commit, and git history is the record of
every result.


Inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
(Takehi, Teoh, Zhang and Khattab, 2026): frontier LLMs can read and write network weights like code.
Taladro asks the same of object detectors: edit YOLOv9-s and RF-DETR-n weights directly (class
biases, head, neck) and see whether COCO mAP goes up.

See [SPEC.md](SPEC.md) for the full design.

**Trust model.** Agents run with a workspace-wide Modal token and a deploy key that can push their
own branches but not `master` (enforced by a GitHub ruleset). The budget cap and the ban on sealed
data are enforced by `eval_dev` and stated in `prompts/program.md`; beyond that the agents are
trusted (SPEC section 0b).

## Status

**Phase 0 (measure): done.** The RF20-short baselines are deferred until a YOLO edit shows a val2017
gain (see SPEC section 6).

![COCO val2017 baselines](bench/plots/val2017_baseline.png)

| Model | dev mAP50-95 | val2017 (measured) | val2017 (published) | dev eval on T4 |
|---|---|---|---|---|
| YOLOv9-s | 0.5666 | 0.4639 | 0.4572 | ~104 s, ~$0.025 |
| RF-DETR-n | 0.5411 | 0.4803 | 0.4840 | ~129 s, ~$0.031 |

- **Splits:** dev is 5,000 images held out of train2017 (so dev mAP reads higher than val2017). The
  sealed split is val2017. calib is the rest of train2017, and smoke is 8 images. They are built
  with seed 20261214 and do not overlap.
- **Determinism:** the same weights give the same mAP across repeats and fresh containers. mAP
  differs between GPU types in the 5th decimal, so every comparison uses one GPU type (T4).
- **Published gap:** measured val2017 differs from the published LibreYOLO numbers by +0.0067
  (YOLOv9-s) and -0.0037 (RF-DETR-n). Batch size is not the cause (batch 1 gives identical numbers).
  The gap is attributed to LibreYOLO 1.8.0 vs the version used for the published numbers. Search
  results are compared against the measured baselines.
- **GPU:** T4 for evals and RF20 fine-tunes. An L40S sat about 80% idle on the data loader during
  fine-tunes and cost about 20% more per job.
- All numbers come from runs recorded in `bench/costs.json` and `bench/baselines.json`. Render the
  plot with `uv run taladro plot baselines`.

**Phase 1 (one agent, one hour, YOLOv9-s): running.** Agent prompt: [`prompts/program.md`](prompts/program.md);
direction: [`exp/yolo9s/p1/directions/agent-0.md`](exp/yolo9s/p1/directions/agent-0.md). The dev hill
climb (`uv run taladro plot run --run p1`) goes here when the run ends.

## Quickstart

```sh
cp .env.example .env   # fill in the values (SPEC section 0b)
uv sync
uv run taladro setup   # Modal secrets, volumes, eval app
uv run taladro data coco
uv run taladro bench smoke
```
