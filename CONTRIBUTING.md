# Contributing to Tamagotchi

Tamagotchi is a small, hackable research harness. The best contributions make a *tiny* model more
capable through the **harness**, not by reaching for a bigger model.

## Good first contributions

- **🏆 Run a model on the benchmark.** Pull a small model, run `uv run python eval/run_eval.py
  --model <model>`, and PR a row into [`eval/LEADERBOARD.md`](eval/LEADERBOARD.md) with your
  `eval/results/*.json` attached. Especially wanted: non-Llama families (Qwen, Gemma, Phi), the
  smallest model that clears 80%, quantization sweeps.
- **🧩 Add a hard benchmark task.** Tier 6 ("the scattered web") and tier 7 ("gated properties") are
  the frontier. A great task has a frozen, browse-verifiable answer and a plausible-but-wrong
  distractor that ranks higher. Add it to `eval/tasks.yaml` with a `source` URL and the date you
  verified it.
- **🔧 A new harness primitive.** If you find a class of question the hound fails, the fix is almost
  always a deterministic primitive (like auto-finish or the grounding guard), not "use a bigger
  model." See [`docs/how-it-works.md`](docs/how-it-works.md) for the existing ones.

## Dev setup

```bash
ollama pull llama3.2:3b
docker compose -f searxng/docker-compose.yml up -d
uv sync && uv run playwright install chromium
uv run python eval/run_eval.py --only eiffel-year     # smoke test
```

## Ground rules

- **Don't overfit the benchmark.** A change that passes one task by hard-coding its shape, but would
  fail a sibling task, isn't a win. The tasks are a proxy for real foraging.
- **Honesty is the product.** Never weaken the anti-fabrication guards (URL liveness, number
  grounding, gate detection) to bump a score. A confident wrong answer is the worst outcome.
- **Keep it local & keyless.** No required cloud APIs, no telemetry.
- Keep PRs focused and describe what moved on the benchmark (before/after, per-tier).

By contributing you agree your work is licensed under the project's MIT license.
