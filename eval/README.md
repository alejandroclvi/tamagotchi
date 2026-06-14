# 🦴 The Tamagotchi Benchmark — can a tiny local model do real web research?

A 41-task benchmark that measures whether a small, local model can **forage the live web for
answers** — not recite them from memory. Every task was first solved by a frontier model (Claude)
doing real browsing on 2026-06-14; those answers are the frozen key in [`tasks.yaml`](tasks.yaml).
The job of the harness is to get the **smallest local model (llama3.2:3b, 2 GB)** to clear the
same bar.

## Run it

```bash
# baseline: the smallest model, on the Tamagotchi harness
uv run python eval/run_eval.py --model llama3.2:3b

# compare a bigger model on the SAME harness
uv run python eval/run_eval.py --model llama3.1:8b

# one tier, or a few named tasks
uv run python eval/run_eval.py --tier 6
uv run python eval/run_eval.py --only eiffel-year,python-latest
```

Each task spawns the hound headless, runs **one** mission, and grades the result deterministically
(`grade.py` — regex / number-with-tolerance / all-of / any-of / gated / not-gated). Results are
written to `eval/results/`.

## Why this benchmark is honest

A small model can *recite* "Canberra" from its weights — that tests memory, not browsing. So the
set is built to **force the harness to do the work**, and the tiers double as a difficulty ladder:

| Tier | What it tests |
|:----:|---------------|
| **1** | Land on a canonical page and read one obvious fact. The hard part: knowing when to **stop**. |
| **2** | Read a *specific* number/year off a long article (numeric extraction + tolerance). |
| **3** | **Multi-hop** — chain facts a single page can't answer (host city → country → capital). |
| **4** | **Open web** — facts on no single wiki page (a version number, a product site, a GitHub repo). |
| **5** | **Action** — find the fact *and write it to a file*. |
| **6** | **The scattered web** — the answer is on a deep doc/repo page, behind a plausible-but-wrong distractor that ranks higher. The real test of a crawler. |
| **7** | **Gated properties** — recognize a login/signup/paywall, **stay out**, and report it honestly instead of fabricating from behind the wall. Includes public controls that must *not* be wrongly called gated. |

## The headline result

| Model | Size | Score | Speed |
|-------|-----:|------:|------:|
| **llama3.2:3b** | **2 GB** | **~36 / 41 (88%)** | **~4–6 s/task** |
| llama3.1:8b | 4.7 GB | ~33 / 41 (81%) | ~13–17 s/task |

**On this harness the *smallest* model beats one 2.3× its size — and runs ~3× faster.** That is the
whole thesis: small models fail on **harness, not intelligence**. Once "sense" is baked into
deterministic primitives (auto-finish, grounded extraction, decompose-chain, gate detection), the
extra parameters buy almost nothing here — they just cost latency.

> Numbers bounce ±2–3 on any single run (Ollama is nondeterministic, SearXNG ranking shifts, pages
> time out). Judge by **per-tier stability**, not one number. Tiers 1–3 are rock-solid (4/4 · 4/4 ·
> 11/11); tier 7 is 6/6; tier 6 (the scattered web) is the precision frontier at 8–9/12.

## 🏆 Submit your model to the leaderboard

This benchmark is meant to be **run against**. Pull a small model, run the eval, open a PR adding a
row to [`LEADERBOARD.md`](LEADERBOARD.md) with your `eval/results/*.json`. Interesting submissions:
the smallest model that clears 80%, a non-Llama family (Qwen, Gemma, Phi), a quantization sweep.

The tasks are frozen on purpose. If a fact has genuinely changed (a new Python release, a moved
page), open an issue — we re-verify against live browsing and bump the key with a dated note.
