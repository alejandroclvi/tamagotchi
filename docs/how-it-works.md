# How Tamagotchi works — the intelligence is in the harness

Tamagotchi's whole premise: a 2 GB language model is not smart enough to *plan a research task, search,
read the right source, carry facts across pages, and know when to stop* — all at once. That bundle
is what breaks small models. But almost every piece of it can be moved **out of the model and into
deterministic code**. What's left for the model is narrow enough that a tiny one does it reliably.

This document explains the harness, the primitives that make a small model competent, and the
hard-won lessons behind each one.

## The core loop

For a single-fact question, the hound runs a tight ReAct loop:

1. **Search** the question on a local SearXNG (no captcha, returns JSON). The answer is often already
   in a result *snippet* — SearXNG returns descriptions, like Google. **Snippet-first** is the single
   biggest speedup: most facts need zero navigation.
2. If not in the snippets, **rank results by authority** (`_authority_score`) — an official doc/repo
   outranks a tutorial blog — open the top page, and **read it whole** (~14k chars, not the first
   1,100), foraging to the on-topic section.
3. **Extract**, then **auto-finish**. This is the keystone primitive (see below).

A slower reasoning model runs as a **subconscious** in a parallel thread: it never touches the page,
it only watches the hound's recent trajectory and posts a short course-correction when the hound gets
distracted (clicking an image, looping on a dead page).

## The primitives that made a small model win

Each of these took the model's job and turned it into code. Together they moved llama3.2:3b from
44% to ~88% on the benchmark — and made it *faster than* an 8B model.

### 1. Auto-finish — "know when you're done"
The 3b model lands on the page with the answer in plain view... and then can't say `done`. It tries
to type the answer into the page and loops until it runs out of steps. **Fix:** the harness runs a
deterministic `extract_answer` after *every* navigation and finishes the moment the page answers the
goal. "Knowing when you're done" stopped being a model decision (which the 3b fails) and became a
harness guarantee.

### 2. A real, no-captcha search backend (SearXNG)
Every consumer search engine captchas a bot, and a Wikipedia-only fetcher can't answer "what's the
latest Python version." A local SearXNG behind the `search` action turned a Wikipedia fetcher into a
real web researcher — and unlocked the snippet-first speedup.

### 3. Multi-hop decompose-chain
Some questions can't be answered by any single page: *"the capital of the country that won the 2018
World Cup."* The harness detects these, **decomposes** the question into a chain of one-fact lookups
(`{1}`, `{2}` placeholders), forages each hop, and substitutes answers forward. This is the thesis in
miniature: a **planner + fast scouts** (small models orchestrated) chaining reasoning a single bigger
model won't.

Build lessons:
- The planner must be **llama3.2:3b with `format=json`** — deterministic, no `<think>` block.
  Using the reasoning model as the *primary* planner was flaky: its long `<think>` overran the token
  budget and truncated the JSON. The reasoner is the big-budget *fallback*.
- **Temperature 0** on extraction and decomposition kills run-to-run variance.
- Small models write **off-by-one `{n}` references** — clamp an out-of-range placeholder to the most
  recent fact.

### 4. Honest by construction (anti-fabrication)
A web tool that invents answers is worse than useless. So the model is treated as a **text-locator
over retrieved content, never a source of facts**:
- **Grounding guard** — every extracted answer must literally appear in the snippets/page it claims.
  An answer the model "knows" but that isn't in the retrieved text is a memory-guess → re-verify on a
  real page, or it's a **miss, not a guess**.
- **URL-liveness gate** — every URL in an answer is HTTP-checked; a dead/404 link is replaced with a
  real one or stripped. (This caught a fabricated Guardian link in testing.)
- **Number grounding** — a number in an answer must appear on the page, or it's rejected. (Killed
  confidently-wrong "30000ms" / "60 seconds" guesses.)

### 5. Gate-awareness — "don't piss in a yard you can't get into"
If a target is behind a login/signup/paywall, the harness **recognizes the gate** (redirect to a
login URL, password fields on thin content, auth phrases, bot/CAPTCHA walls), does **not** try to log
in, reads whatever public content exists, and — if driven back to the gate — **stops and says so**
rather than fabricating what's behind it. A mere login *link* in a public page's nav (GitHub, Hacker
News) is correctly **not** treated as a gate.

## "The Pack" — orchestrating specialist tiny models

Beyond the single hound, Tamagotchi runs roles that collaborate:
- 🧭 **Planner** — decomposes the question.
- 🐕 **Scout** — the fast hound that forages each fact.
- 🔍 **Skeptic** — a bigger model (the "elder") that grounds the *final* answer in a real page and
  stamps it ✓ verified or ⚠ flagged. It's a second opinion that flags by default and never silently
  overwrites a good answer (it once "corrected" a right answer into a wrong one — so self-heal is
  opt-in).

The Skeptic is why the 8B model still earns its keep here: not as the researcher, but as the verifier.

## Where the design came from

Several principles are borrowed from biology and earlier experiments, and they're baked into the
harness so the tiny model only does the final, narrow step:
- **One job + a strict output contract + retry-with-feedback** beats one model trying to do everything.
- **A membrane asserts only what's deterministically true** — verify "the output changed the input,"
  never a brittle invented content check (an over-eager check once rejected a *correct* translation).
- **Reject plausible-but-wrong** — for code, write → run → verify against a checkable criterion; for
  facts, ground every claim in retrieved text.
- **Reasoning belongs at the orchestrator, not the workers** — matches the 2026 small-agents
  literature, and what this project hit empirically.

## Roadmap

The north star is **The Pack** made fully visible: a colony of specialist tiny models that
collaborate *and visibly disagree and converge* — rendered on the Glass Brain as fact cards, red-yarn
hops, and the Skeptic crossing out wrong leads. Cerebral activity you can watch; emergence you can
clip. The single hound and the Skeptic are the first two members.

Other open frontiers (documented as benchmark misses, not bugs): doc-precision on the "scattered web"
(tier 6), and freshness on fast-moving facts. Contributions welcome — especially **new hard tasks**
and **new tiny models for the leaderboard**.
