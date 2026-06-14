<div align="center">

# 🦴 Tamagotchi

### A 2 GB AI that researches the open web — running entirely on your laptop.

**No API key. No cloud. No subscription.** Tamagotchi is a small local model wrapped in a harness that
turns it into a real web researcher: it searches, reads the right source, chains clues across
pages, refuses to make things up — and you **watch it work** on a live detective board.

On its own [benchmark](eval/), the smallest model (llama3.2:3b, **2 GB**) **beats Llama-3.1-8B —
a model 2.3× its size — at ~3× the speed.**

<!-- TODO: drop the demo GIF here once recorded -->
<!-- ![Tamagotchi sniffing out a multi-hop answer](docs/demo.gif) -->

`watch the hound · race the giant · 41-task benchmark · 100% local`

</div>

---

## The idea in one line

> **The intelligence is in the harness, not the model.** A 2 GB model can't reliably *plan, search,
> read, and stop on its own* — but a deterministic harness around it can. Bake "sense" into the
> scaffold and a tiny model does research that a 5× larger one fumbles.

This isn't a trick. It reproduces a 2026 research finding ("reasoning belongs at the **orchestrator**,
not the sub-agents") on a model small enough to run on any laptop. See [how it works](docs/how-it-works.md).

## Quick start

You need three free things: [**Ollama**](https://ollama.com), **Docker** (for local search), and
[**uv**](https://docs.astral.sh/uv/).

```bash
# 1. pull the hero model (2 GB) — Tamagotchi runs on the SMALLEST model that works
ollama pull llama3.2:3b

# 2. start a local, no-captcha search backend (SearXNG)
docker compose -f searxng/docker-compose.yml up -d

# 3. install Tamagotchi + its browser
uv sync
uv run playwright install chromium

# 4. open the Glass Brain and watch it hunt
uv run python server.py        # → http://127.0.0.1:8770
```

Open the page, type a question (*"what is the capital of the country that won the 2018 World Cup?"*),
and watch the hound search, open pages, chain the hops, and land the answer — narrated live.

Prefer the command line?

```bash
uv run python hound.py --task "What is the latest stable version of Python?"
# → BROWSER_RESULT:{"ok": true, "result": "3.14", "steps": 2}
```

> **Want the full show** (multi-hop reasoning + a Skeptic that double-checks the answer)? Also pull
> `ollama pull deepseek-r1:7b` and `ollama pull llama3.1:8b`. Single-hop facts work with just the 2 GB model.

## What makes it different

| | Tamagotchi |
|---|---|
| 🐕 **Watchable** | A live "detective board" renders every search, page open, and reasoning hop as fact cards strung with red yarn. Not a text box — a creature you watch think. |
| 🪶 **Smallest-model-first** | Built to make the *2 GB* model win. Bigger models are slower here and no more accurate — proven on the benchmark. |
| 🚫 **Honest by construction** | Won't fabricate. Every URL is liveness-checked; every number must appear on the page; if a site is behind a login wall, it says so and **stays out** instead of inventing what's behind it. |
| 🔒 **100% local & private** | Ollama + a local SearXNG. The only network egress is the pages it chooses to read. No keys, no telemetry, no provider bill. |
| 📊 **Benchmarked** | Ships with a 41-task public benchmark and a leaderboard — bring your own tiny model. |

## How the hound thinks

```
question ──► is it multi-hop? ──► decompose into a chain of one-fact lookups
                  │ no                         │
                  ▼                            ▼
            search (SearXNG)            forage each hop:  search → rank by authority →
                  │                     open the right page → read it whole → extract
                  ▼                            │  (every answer must be grounded in the text)
       answer in the snippet?  ◄───────────────┘
                  │                            ▼
                  ▼                     🔍 Skeptic (a bigger model) verifies the final
            done — grounded             answer against a real page ──► ✓ or ⚠ flagged
```

- **The hound** (llama3.2:3b) is fast System-1: one tiny page view, one JSON action per step.
- **The subconscious** (deepseek-r1:7b) reasons in a background thread and nudges the hound when it
  gets distracted — without ever touching the page.
- **The Skeptic** (llama3.1:8b) is the elder of "The Pack" — it grounds the final answer in a live page.

Full write-up: [`docs/how-it-works.md`](docs/how-it-works.md).

## The benchmark

```bash
uv run python eval/run_eval.py --model llama3.2:3b
```

41 tasks across 7 tiers — from "read one fact off a page" to "the answer is on a deep doc page behind
a plausible-but-wrong distractor" to "recognize a paywall and don't fabricate." Every answer was
frozen by a frontier model doing real browsing. **[Read the benchmark →](eval/)**

| Model | Size | Score | Speed |
|-------|-----:|------:|------:|
| **llama3.2:3b** | **2 GB** | **~36/41 (88%)** | **~5 s/task** |
| llama3.1:8b | 4.7 GB | ~33/41 (81%) | ~15 s/task |

## Project layout

```
hound.py            the harness — the whole research engine (search, deep-read, decompose, gate-aware)
server.py           the Glass Brain web server (FastAPI; reads run-state, spawns the hound)
web/brain.html      the live detective board you watch
eval/               the 41-task benchmark + grader + leaderboard
searxng/            one-command local search backend (Docker)
docs/               how it works + the design thesis
```

## Status & honesty

Tamagotchi is a research toy that does something real. Numbers bounce run-to-run (Ollama is
nondeterministic). Tiers 1–3 are rock-solid; the "scattered web" tier 6 is the precision frontier.
The roadmap (["The Pack"](docs/how-it-works.md#roadmap)) is a visible colony of specialist tiny
models that collaborate to out-think a big one. PRs, models for the leaderboard, and hard new
benchmark tasks all welcome — see [CONTRIBUTING](CONTRIBUTING.md).

## License

MIT © [mclg.dev](https://mclg.dev). Built with small models, on purpose.
