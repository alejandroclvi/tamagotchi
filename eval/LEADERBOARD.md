# 🏆 Tamagotchi Benchmark Leaderboard

Pass rate on the 41-task `stable` set (`uv run python eval/run_eval.py --model <model>`). Runs
bounce ±2–3 — judge by per-tier stability too. **Submit a row via PR** with your `eval/results/*.json`.

| Model | Size | Score | Speed/task | Mind | Date | Notes |
|-------|-----:|------:|-----------:|:----:|------|-------|
| llama3.2:3b | 2.0 GB | ~36/41 (88%) | ~5 s | off | 2026-06-14 | reference run — the hero |
| llama3.1:8b | 4.7 GB | ~33/41 (81%) | ~15 s | off | 2026-06-14 | 2.3× bigger, slower AND lower |

*Want a row here? See [the benchmark README](README.md#-submit-your-model-to-the-leaderboard).*
