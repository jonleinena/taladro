# Taladro

![A cat drilling another cat's brain](https://media1.tenor.com/m/Gn7IJq_f50YAAAAd/cat-fixing-brain-cat-drilling.gif)

*Taladro* is Spanish for "drill". An LLM agent drilling into the "brain" of another AI is the
meme for weight-space programming, and this project is that meme taken literally.

Parallel autoresearch for weight-space programming. N Codex agents run in Modal Sandboxes. Each
one edits a detector's weights (and its architecture) directly, without gradient training, and
hill-climbs a fixed metric. An improvement is a git commit, and git history is the record of
every result.

Status: plan, nothing implemented yet. See [SPEC.md](SPEC.md) for the full design.
