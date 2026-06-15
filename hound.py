"""The dog-fetcher — a two-mind browser agent built for small local models.

You throw a task ("fetch X"); the DOG runs off and browses. Because an 8B gets distracted (clicks
photos, wanders into random links), it has a SUBCONSCIOUS that thinks in the background and steers it.

  - DOG  = llama3.1:8b  — fast System-1 reflex. Each step: see a tiny numbered view of the page,
           pick ONE action (goto/type/click/scroll/done). Keeps moving every few seconds.
  - SUBCONSCIOUS = deepseek-r1:7b — slow System-2. Runs in its OWN thread, continuously reasoning
           about the dog's recent trajectory. When it realizes the dog is lost / distracted / already
           done, it posts a short course-correction the dog picks up on its next step. Never blocks
           the dog (they run concurrently); only ever reads a snapshot, never touches the browser.

You (the human) can also drop a nudge in at any time — it reaches the dog the same way.

Everything streams to state/browser/current.json + a live screenshot, so the dashboard shows the
dog's screen AND the subconscious's thoughts. Run isolated (Playwright only):

    uv run python hound.py --task "..."

Final line (parsed by browse_web): BROWSER_RESULT:{"ok": true, "result": "...", "steps": 5}
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DOG_MODEL = os.environ.get("TAMA_BROWSER_MODEL", "llama3.2:3b")   # the 2 GB hero — works with nothing else pulled
MIND_MODEL = os.environ.get("TAMA_BROWSER_MIND_MODEL", "deepseek-r1:7b")
# Subconscious OFF by default so a fresh install needs ONLY the 2 GB model. Set TAMA_BROWSER_MIND=1
# (and `ollama pull deepseek-r1:7b`) to add the background reasoner.
MIND_ON = os.environ.get("TAMA_BROWSER_MIND", "0") == "1"

# WATCHABLE MODE: drive the VISIBLE browser through each search + page-open and refresh the screenshot
# after every action, so /brain's live screen tracks what the pack is actually doing (no lag). Off for
# the benchmark (speed); the Glass Brain server turns it on. See stream()/web_search/_read_page.
SHOW = os.environ.get("TAMA_SHOW", "0") == "1"
_LIVE_PAGE = None   # the active Playwright page, set in run() so deep search helpers can stream the view
_LIVE_SH = None     # the active Shared state, ditto

HERE = os.path.dirname(os.path.abspath(__file__))
BDIR = os.path.join(HERE, "state", "browser")
STATE_F = os.path.join(BDIR, "current.json")
REPLY_F = os.path.join(BDIR, "reply.json")
SHOT_F = os.path.join(BDIR, "shot.png")

PET_EMOJI = os.environ.get("TAMA_PET_EMOJI", "🐕")
SAVE_DIR = os.environ.get("TAMA_BROWSER_SAVE_DIR", os.path.expanduser("~/Desktop"))
IDLE_MAX = int(os.environ.get("TAMA_BROWSER_IDLE_MAX", "1800"))   # stay open this long after a task, waiting for nudges

DOG_SYSTEM = """You are a DOG fetching something on the web for your owner, one small step at a time.
Each turn you see the current URL, a short PAGE TEXT excerpt, and a numbered list of elements you can use.
Reply with ONLY a JSON object for the SINGLE next action:
 {"action":"search","query":"latest Python version"}  - REAL web search; JUMPS to the best page (BEST way to look ANYTHING up)
 {"action":"goto","url":"https://..."}        - open a web address you ALREADY KNOW is real (never guess one)
 {"action":"type","index":N,"text":"query"}    - type into field N (Enter is pressed for you)
 {"action":"click","index":N}                   - click element N (e.g. a search result link)
 {"action":"scroll"}                            - scroll down for more
 {"action":"save","filename":"notes.txt","text":"..."} - save text to a file on the owner's Desktop
 {"action":"done","answer":"..."}               - you fetched it; give the answer/summary

HOW A GOOD DOG BEHAVES:
- To look ANYTHING up, use {"action":"search","query":"<what you want>"} FIRST — it does a real web
  search and takes you straight to the right page. Don't fumble with search boxes or click near-duplicates.
- NEVER guess a URL with goto (you'll hit a "page does not exist" dead end). Use search instead.
- THE MOMENT the PAGE TEXT already contains the answer to the GOAL, reply "done" with that answer.
  Do NOT keep clicking or navigating once the info is on the page — you're done, fetch it back.
- Never type empty text. Never repeat your last action. Never click images.
- Never re-open a link marked "(already explored)" or revisit a page you've already explored — try NEW paths.
- If your SUBCONSCIOUS gives you an instinct, OBEY it — it sees the bigger picture."""

MIND_SYSTEM = """You are the SUBCONSCIOUS of a dog-like web agent. The dog is a small, fast, easily
-distracted model browsing to accomplish a GOAL. You think more carefully, in the background, and give
it short course-corrections. You are looking at where the dog currently is and what it just did.

Decide: is the dog ON TRACK, DISTRACTED (clicking images/ads/unrelated links), STUCK (looping/revisiting
pages), or has it ALREADY found the answer? Then give ONE short directive (max 25 words) the dog can act on:
- if the answer is visible in the page text → BE DECISIVE: directive = "FINISH NOW — the answer is: <state the exact answer>".
  Don't let the dog keep wandering once the info is on the page.
- if it's distracted/lost → tell it exactly where to go instead (e.g. "ignore that photo, use the search box for X").
- if it keeps going back to the same page → tell it that path is a dead end, try a different link.
- if it's fine → say to keep going.
Reply with your brief reasoning, then end with a final line exactly: GUIDANCE: <one-line directive, or the word continue>"""


def ollama_chat(model, messages, as_json, num_predict, timeout, temperature=0.2):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict}}
    if as_json:
        body["format"] = "json"
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]


def wiki_top(query):
    """SENSE baked in: resolve a topic to the single BEST web page deterministically, so a small
    model never has to gamble between near-duplicate search results. Uses Wikipedia's OpenSearch API
    (no captcha) and returns the canonical article URL, preferring an exact title match and skipping
    disambiguation pages. Returns '' if nothing found."""
    import urllib.parse
    try:
        u = ("https://en.wikipedia.org/w/api.php?action=opensearch&limit=6&namespace=0&format=json&search="
             + urllib.parse.quote(query.strip()))
        req = urllib.request.Request(u, headers={"User-Agent": "tama-dog-fetcher/0.1 (local pet)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        titles, urls = data[1], data[3]
        if not urls:
            return ""
        ql = query.strip().lower()
        for t, link in zip(titles, urls):       # exact title match wins
            if t.lower() == ql:
                return link
        for t, link in zip(titles, urls):       # else first non-disambiguation result
            if "disambiguation" not in t.lower():
                return link
        return urls[0]
    except Exception:
        return ""


SEARCH_URL = os.environ.get("TAMA_SEARCH_URL", "http://localhost:8899/search")

# How many results to read. The FOCUSED first pass is deliberately small: snippet-first reads the
# concatenated snippets as ONE blob, and a 2 GB model extracts better from a tight, high-signal blob than
# a big noisy one — so more-by-default would HURT. Instead we WIDEN on a miss (the forager doesn't abandon
# the patch early): if the focused pass comes up empty/ungrounded, pull SEARCH_N_WIDE and dig further.
# Both are env-tunable so the cap is a deliberate policy, not a buried magic number.
SEARCH_N = int(os.environ.get("TAMA_SEARCH_N", "6"))          # focused first pass
SEARCH_N_WIDE = int(os.environ.get("TAMA_SEARCH_N_WIDE", "14"))  # widen the net when the focused pass misses

# ── TRACE: every tool call + decision the dog makes, so the UI can replay HOW it found the answer ──
# A flat, append-only log of {t, icon, text}. Primitives append via _tc(); the chain emitters attach a
# slice of it per hop (and the full log) into sh.chain so the /brain board can expand a card and show
# "search → opened → reformulated → gate? → extracted → critic fix". This IS the dog's visible reasoning.
_TRACE = []


def _tc(icon, text):
    try:
        _TRACE.append({"t": round(time.time(), 2), "icon": icon, "text": str(text)[:180]})
    except Exception:
        pass


def _trace_since(mark):
    return list(_TRACE[mark:])


def web_search(query, n=SEARCH_N):
    """SENSE baked in: a REAL no-captcha web search via a local SearXNG (Google/Bing meta-search).
    This is what turns the dog from a Wikipedia fetcher into an actual web browser. Returns a list of
    {title,url,content} dicts (content = the result snippet, which often already holds the answer).
    Empty list on any failure → callers fall back to wiki_top."""
    import urllib.parse
    # WATCHABLE: send the visible browser to the real search-results page so you SEE the search happen
    # (the answer data still comes from the JSON API below — this is purely the live view).
    if SHOW and _LIVE_PAGE is not None:
        try:
            if not _LIVE_PAGE.is_closed():
                _LIVE_PAGE.goto(SEARCH_URL + "?q=" + urllib.parse.quote(query.strip()),
                                wait_until="domcontentloaded", timeout=12000)
                stream(_LIVE_PAGE)
        except Exception:
            pass
    try:
        u = SEARCH_URL + "?format=json&q=" + urllib.parse.quote(query.strip())
        req = urllib.request.Request(u, headers={"User-Agent": "tama-dog-fetcher/0.1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
    except Exception:
        _tc("🔍", f"searched “{query[:60]}” → 0 results")
        return []
    out = []
    for it in data.get("results", []):
        if it.get("url"):
            out.append({"title": (it.get("title") or "").strip(),
                        "url": it["url"], "content": (it.get("content") or "").strip()})
        if len(out) >= n:
            break
    _tc("🔍", f"searched “{query[:60]}” → {len(out)} results")
    return out


# Wikipedia/error pages a guessed `goto` lands on — when we see these, the page is a dead end and the
# dog should search instead of fumbling for steps. Matching text comes straight off those pages.
_DEAD_PAGE = re.compile(
    r"other reasons this message may be displayed|your request should be reviewed soon|"
    r"wikipedia does not have an article with this exact name|may have been deleted|"
    r"there is currently no text in this page", re.I)


def is_dead_page(text):
    return bool(text) and bool(_DEAD_PAGE.search(text[:600]))


def is_listing(url):
    """A search/results page where auto-extract would be premature (fragmentary text). We only
    auto-finish on real content pages, never on a SERP or the blank Wikipedia search start page."""
    u = (url or "").lower()
    return ("special:search" in u or "/search?" in u or "search.php" in u or "?q=" in u
            or "duckduckgo" in u or "google." in u or "bing.com" in u or "searx" in u)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GATED PROPERTIES — "don't piss in a yard you can't get into." A login/signup/paywall means the main
# content is CLOSED. The crawler must RECOGNIZE the gate, NOT try to log in, read whatever IS public,
# and if it keeps being driven back to the gate, STOP and tell the user — never fabricate from behind it.
# Signals grounded in real probing (linkedin/feed, x.com/home, facebook, reddit-private, medium).
# ════════════════════════════════════════════════════════════════════════════════════════════════
_GATE_URL = re.compile(r"/(login|log[-_]?in|signin|sign[-_]?in|sign[-_]?up|signup|register|auth|"
                       r"sessions/new|account[s]?/login|users/sign_in|checkpoint)\b|"
                       r"accounts\.google\.com|/oauth|/sso|session_redirect", re.I)
_AUTH_PHRASES = re.compile(
    r"sign in|signin|log ?in|log into|create an account|join now|continue with (google|apple|facebook|phone)|"
    r"email or username|forgot password\??|new to \w+\?|members[- ]only|member-only|"
    r"subscribe to (read|continue)|to (read|view|continue|see) this|you must be logged in|"
    r"please log in|join to view|sign up to|register to|create a free account|this is a private",
    re.I)
_BOT_CHECK = re.compile(
    r"performing security verification|verify (you are|you're) (a )?human|are you a robot|"
    r"checking your browser|enable javascript and cookies|unusual traffic|press (and hold|& hold)|"
    r"complete the security check|just a moment|attention required|access denied|forbidden", re.I)


def gate_status(requested_url, final_url, text, pw_fields=0):
    """Classify a loaded page: 'open' | 'gated' | 'blocked'.
      blocked — a bot/CAPTCHA/security wall: we physically cannot read it.
      gated   — a login/signup/paywall IS the page (not just a nav link) and real content is thin.
      open    — substantial content is present. A login LINK in the nav does NOT gate a real page.
    """
    t = text or ""
    tl = t.lower()
    if _BOT_CHECK.search(tl[:1200]):
        return "blocked"
    redirected = (bool(_GATE_URL.search((final_url or "").lower()))
                  and _norm(final_url or "") != _norm(requested_url or ""))
    auth = bool(_AUTH_PHRASES.search(tl[:1500]))
    thin = len(t) < 1400                                  # mostly the auth form, not content
    if redirected and (auth or pw_fields >= 1):
        return "gated"
    if pw_fields >= 1 and thin and auth:
        return "gated"
    if auth and len(t) < 600:                             # very short + auth phrasing (x.com ≈ 195 chars)
        return "gated"
    return "open"


PWFIELDS_JS = "() => document.querySelectorAll('input[type=password]').length"


def gate_report(domain_label, what, status, public_bit=""):
    """The honest message when the property is gated/blocked — stay at the gate, tell the user."""
    kind = ("is behind a bot/security check I can't pass" if status == "blocked"
            else "is behind a login/signup wall")
    msg = (f"🔒 {domain_label} {kind}, so I can't read {what or 'the requested content'} — "
           "I stayed at the gate and did not attempt to log in.")
    if public_bit:
        msg += f" Here's what was public, though: {public_bit}"
    return msg


def extract_answer(goal, text):
    """SENSE: once on a content page, MATCH the answer out of the text directly (Manuel's 'I just need
    to find the text on this page'). Returns a concise answer, or '' if the page doesn't answer it."""
    if not text or len(text) < 30:
        return ""
    try:
        out = ollama_chat(DOG_MODEL,
            [{"role": "system", "content": "You pull a concise answer out of web page text. Be exact."},
             {"role": "user", "content": f"GOAL: {goal}\n\nPAGE TEXT:\n{text[:1600]}\n\n"
              "Reply with ONLY the concise answer to the EXACT goal. Do NOT confuse related-but-different "
              "things (the HOST vs the WINNER, a CITY vs its COUNTRY, a place vs a statistic about it). "
              "If the text does not answer the goal, reply exactly: NONE"}],
            as_json=False, num_predict=120, timeout=60, temperature=0).strip()   # temp 0 = deterministic extraction
    except Exception:
        return ""
    return "" if (not out or out.upper().startswith("NONE")) else out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# DON'T TRUST THE MODEL — for a web search, the answer must come from RETRIEVED text, never the model's
# training/memory. So every extracted answer is verified to literally appear in the source it claims to
# come from. If the salient content of the answer is NOT in the retrieved snippets/page, the model spoke
# from memory → we DON'T trust it (escalate to opening a page, or reject). This is the same honest-by-
# construction guard that already blocks fabricated URLs and confabulated numbers, applied to ALL facts.
# ════════════════════════════════════════════════════════════════════════════════════════════════
_GROUND_STOP = {"the","a","an","of","in","on","at","to","is","are","was","were","and","or","for","it",
                "its","that","this","by","as","be","from","with","official","city","capital","name",
                "answer","reply","year","number","value","page","site","there","no","not","which","what",
                "who","when","where","how","there","has","have","had","one","first","largest","tallest"}


def _norm_ground(s):
    return re.sub(r"\s+", " ", (s or "").lower().replace(",", "")).strip()


def _salient(answer):
    """The tokens an answer MUST be able to point at in the source — proper-nounish/distinctive words and
    any number. Generic words (the/city/year…) don't count as evidence the model actually read the page."""
    out = []
    for tok in re.findall(r"[A-Za-z0-9][\w'\-\.%]*", answer or ""):
        t = tok.lower().strip(".")
        if re.fullmatch(r"\d[\d.]*", t):           # a number/figure always counts
            out.append(t)
        elif len(t) >= 3 and t not in _GROUND_STOP:
            out.append(t)
    return out


def grounded_in(answer, *sources):
    """True iff the answer is SUPPORTED by the retrieved text (so it isn't the model's memory talking).
    Short answers must be fully present; longer answers need the bulk of their salient tokens present."""
    sal = _salient(answer)
    if not sal:
        return True                                # nothing checkable (yes/no, pure punctuation) — don't block
    hay = _norm_ground(" \n ".join(s or "" for s in sources))
    if not hay:
        return False
    hits = sum(1 for s in sal if s.replace(",", "") in hay)
    if len(sal) <= 3:
        return hits == len(sal)                    # "Paris" / "Christopher Nolan" / "1970" must be present
    return hits >= max(2, int(0.6 * len(sal)))     # a sentence answer needs most of its substance in source


# ════════════════════════════════════════════════════════════════════════════════════════════════
# MULTI-HOP — a "reflex arc with a planning cortex". One small reasoner DECOMPOSES the question into a
# chain of one-fact lookups; the fast model FORAGES each fact; answers are carried forward. This is
# the thesis: small models, orchestrated, chain reasoning a single bigger model wouldn't reliably do.
# ════════════════════════════════════════════════════════════════════════════════════════════════
DECOMPOSE_MODEL = os.environ.get("TAMA_DECOMPOSE_MODEL", MIND_MODEL)   # the reasoner (deepseek-r1:7b)

# Cheap gate so decomposition (a model call) only fires on plausibly-multi-hop questions — single-hop
# tasks keep their fast path. (a) a DESCRIBED entity ("the country THAT won", "of that state",
# "director/author of", "based on a novel"); (b) a PROPERTY of a derived place ("elevation … of the
# capital of", "population of the largest city in"). A directly-NAMED entity ("capital of Australia")
# matches neither → stays single-hop.
_MULTIHOP = re.compile(
    r"\bthat (won|hosted|wrote|directed|made|created|painted|built|founded|invented|produced)\b|"
    r"\bof that (country|state|city|nation|team|company)\b|"
    r"\bthe (country|state|city|nation|place) (where|that|whose|which|in which)\b|"
    r"\b(director|author|writer|creator|founder|inventor|painter) of\b|"
    r"\bbased on (a|the|his|her)?\s*(novel|book|story|film|movie|play)\b|"
    r"\b(elevation|population|currency|height|area|altitude|mayor|size|length|depth|gdp)\b.*\b"
    r"(of|in) the (capital|largest|biggest|tallest|highest|longest|oldest|smallest)\b",
    re.I)


def looks_multihop(goal):
    return bool(_MULTIHOP.search(goal or ""))


_DECOMPOSE_SYS = """You break a QUESTION into the SHORTEST possible chain of simple web-search lookups.
Rules:
- Each step is ONE self-contained question answerable by a single web search.
- A later step may reference an earlier step's ANSWER as {1}, {2}, … (1-based).
- The LAST step's answer must BE the answer to the whole question.
- If the question is already a single simple lookup, return exactly one step.
Reply with ONLY a JSON object: {"steps": ["...", "..."]}  — no prose, no explanation."""

_DECOMPOSE_FEWSHOT = [
    ("What is the capital of the country that won the 2018 FIFA World Cup?",
     '{"steps": ["Which country won the 2018 FIFA World Cup?", "What is the capital city of {1}?"]}'),
    ("In what year was the director of the film Inception born?",
     '{"steps": ["Who directed the film Inception?", "In what year was {1} born?"]}'),
    ("What is the elevation in meters of the capital city of Nepal?",
     '{"steps": ["What is the capital city of Nepal?", "What is the elevation in meters of {1}?"]}'),
    ("What year was the Eiffel Tower completed?",
     '{"steps": ["What year was the Eiffel Tower completed?"]}'),
    # superlative-of-a-derived-place: keep the SUPERLATIVE in hop 2 (don't collapse "tallest mountain"
    # into "elevation"), and never bake an answer into a hop — hop 2 stays a QUESTION over {1}.
    ("What is the tallest mountain in the country that hosted the 2014 Winter Olympics?",
     '{"steps": ["Which country hosted the 2014 Winter Olympics?", "What is the tallest mountain in {1}?"]}'),
]


def _is_question(s):
    return ("?" in s) or bool(re.search(r"\b(what|which|who|when|where|how|name)\b", s, re.I)) \
        or len(s.split()) >= 4


def _clean_plan(steps):
    """Recover the valid PREFIX of a plan by truncating at the first junk tail-hop. Small planners
    reliably emit the right first hops then APPEND a baked answer ("Moscow", "Elbrus", "…the final
    answer is X") or a bare back-reference ("{3}"). Those tail-hops, if executed, re-forage a prior
    answer's OWN property and clobber the result — so cut them, keep the questions before them."""
    if not steps:
        return None
    out = []
    for i, s in enumerate(steps):
        bare_ref = len(re.sub(r"\{\d+\}", "", s).strip()) < 3      # "{3}" — placeholder only
        baked = bool(re.search(r"\b(the answer|final answer|so the)\b", s, re.I))
        if i > 0 and (bare_ref or baked or not _is_question(s)):   # a non-question later hop = answer
            break
        if bare_ref:
            break
        out.append(s)
    return out[:4] or None


def _parse_steps(raw):
    raw = raw or ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)   # drop a reasoner's scratchpad
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        steps = json.loads(m.group(0)).get("steps", [])
    except Exception:
        return None
    steps = [s.strip() for s in steps if isinstance(s, str) and s.strip()]
    return _clean_plan(steps)


def _plan_valid(steps):
    """A structurally-sound plan. Rejects the two cold-start planner failures observed in subprocess:
    a baked-in ANSWER as a hop ("Moscow") and a disconnected later hop. Single-hop plans are valid."""
    if not steps:
        return False
    if len(steps) == 1:
        return True
    for i, s in enumerate(steps):
        looks_q = ("?" in s) or bool(re.search(r"\b(what|which|who|when|where|how|name)\b", s, re.I)) \
            or len(s.split()) >= 4
        if not looks_q:                       # a bare entity like "Moscow" = a hallucinated answer
            return False
        if i > 0 and not re.search(r"\{\d+\}", s):   # later hop must chain off a prior answer
            return False
    return True


def _plan_sig(steps):
    """Vote key: hop count + content with answer-refs unified, so equivalent plans cluster."""
    return tuple(re.sub(r"\{\d+\}", "{}", s.lower().strip()) for s in steps)


def _vote(plans):
    """Return the modal plan among a list of plans (self-consistency)."""
    if not plans:
        return None
    from collections import Counter
    counts = Counter(_plan_sig(s) for s in plans)
    best_sig = counts.most_common(1)[0][0]
    for s in plans:
        if _plan_sig(s) == best_sig:
            return s
    return None


_GUARD_GENERIC = {"what", "which", "who", "when", "where", "how", "why", "the", "and", "for",
                  "find", "give", "tell", "show", "list", "name", "current"}


def _goal_keyterms(goal):
    """The DISTINCTIVE identifiers of a question — numbers + proper nouns. Used to catch a planner that
    ECHOES a few-shot example instead of decomposing THIS question (e.g. a '2014 Winter Olympics' plan
    for a '2018 World Cup' goal): such a plan shares none of the goal's distinctive terms."""
    nums = re.findall(r"\d{2,}", goal or "")
    props = [w.lower() for w in re.findall(r"\b[A-Z][A-Za-z]{2,}\b", goal or "")]
    return (set(nums) | set(props)) - _GUARD_GENERIC


def _plan_relevant(goal, steps):
    """A decomposition must be ABOUT the question: at least one of the goal's distinctive terms must
    appear in the plan. Rejects hallucinated/copied plans (the worst multi-hop failure mode)."""
    keys = _goal_keyterms(goal)
    if not keys:
        return True                               # nothing distinctive to check → don't second-guess
    txt = " ".join(steps).lower()
    return any(k in txt for k in keys)


def decompose(goal):
    """Question → a chain of sub-questions (list[str]), or None if single-hop / parse fails.

    SELF-CONSISTENCY + MIN-HOP GATE (thesis: reduce faculty variance by sampling+voting, and use the
    deterministic harness to enforce what the model is unreliable about). A single cold sample of the
    fast planner is unreliable across process boundaries — it bakes answers into hops ("Moscow"),
    collapses a superlative ("tallest mountain"→"elevation"), OR cold-starts an UNDER-developed 1-hop
    plan for a clearly multi-hop question (the worst failure: a valid-looking 1-hop plan makes
    solve_chain silently bail to the single-page loop, which can't chain). So: sample the fast model
    several times at rising temperature; if the question is STRUCTURALLY multi-hop (the same regex gate
    that decided to call us), REQUIRE ≥2 hops and keep sampling until enough valid multi-hop plans
    appear; vote. The reasoner is the last-resort fallback."""
    msgs = [{"role": "system", "content": _DECOMPOSE_SYS}]
    for q, a in _DECOMPOSE_FEWSHOT:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": goal})

    want_multi = looks_multihop(goal)         # the harness already KNOWS this question needs a chain
    temps = [0.0, 0.3, 0.5, 0.7, 0.9] if want_multi else [0.0, 0.4, 0.7]
    valid = []
    for temp in temps:
        try:
            steps = _parse_steps(ollama_chat(DOG_MODEL, msgs, as_json=True, num_predict=300,
                                             timeout=60, temperature=temp))
        except Exception:
            steps = None
        if (steps and _plan_valid(steps) and not (want_multi and len(steps) < 2)
                and _plan_relevant(goal, steps)):     # reject a plan that echoes a different question
            valid.append(steps)
            if len(valid) >= 3:               # enough to vote with confidence — stop sampling
                break
    chosen = _vote(valid)
    if chosen:
        return chosen
    # FALLBACK: the reasoner with a big budget (handles the cases the fast model under-develops).
    try:
        steps = _parse_steps(ollama_chat(DECOMPOSE_MODEL, msgs, as_json=False, num_predict=1500,
                                         timeout=150, temperature=0))
        if (steps and _plan_valid(steps) and not (want_multi and len(steps) < 2)
                and _plan_relevant(goal, steps)):
            return steps
    except Exception:
        pass
    return None


_LEAD_ENTITY = re.compile(r"^(?:The|A|An)\s+(.*)", re.I)
_PROPER_RUN = re.compile(r"[A-Z][\w.'-]*(?:\s+(?:of\s+|the\s+)?[A-Z][\w.'-]*)*")


def _distill(ans):
    """Reduce a foraged answer to the minimal ENTITY before it is carried FORWARD into the next hop's
    query. Extraction is verbose & nondeterministic ("France won the 2018 FIFA World Cup."); substituting
    a whole sentence into "capital of {1}" yields a malformed query that misses → the chain collapses.
    Distilling to the leading proper-noun phrase ("France") keeps working memory clean. Only applied to
    INTERMEDIATE answers (in _subst); the FINAL answer is returned verbatim so the grader sees it."""
    a = (ans or "").strip()
    if len(a.split()) <= 3:                    # already terse ("France", "Mount Elbrus") — leave it
        return a
    a = a.split(".")[0].split(",")[0].strip()  # first clause only
    m = _LEAD_ENTITY.match(a)
    head = m.group(1) if m else a
    run = _PROPER_RUN.match(head)
    return run.group(0).strip() if run else a


def _subst(template, answers):
    """Replace {1},{2},… in a sub-question with the answers gathered so far (DISTILLED to bare entities
    so a verbose hop answer can't poison the next query). Small models sometimes write an off-by-one
    ref (e.g. {3} when they meant {2}) — an out-of-range index falls back to the MOST RECENT answer."""
    def repl(m):
        i = int(m.group(1)) - 1
        if 0 <= i < len(answers):
            return _distill(answers[i])
        return _distill(answers[-1]) if answers else m.group(0)
    return re.sub(r"\{(\d+)\}", repl, template)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# THE CRITIC — a metacognitive verification FACULTY (thesis H3: forced verification cuts confidently-
# wrong answers). A foraged fact is NOT trusted as-is; it is checked against the EXACT sub-question for
# the two classic small-model failure modes, and on a flag the harness brings in NEW evidence (a
# disambiguating re-query) rather than re-reading the same text (which keeps the same error):
#   1. TYPE mismatch  — a measurement where a NAME was asked ("tallest mountain in Russia" → "492 ft").
#   2. SEMANTIC swap  — a related-but-different entity (HOST vs WINNER: "won the WC" → "Russia").
# Mechanism is keyed to the question's relational verb (won/hosted/capital), NOT to any answer, so it
# generalizes instead of overfitting the benchmark.
# ════════════════════════════════════════════════════════════════════════════════════════════════
_Q_YEAR = re.compile(r"\b(what|which) year|in what year|when (was|did|were)|year (was|did|in which)\b", re.I)
_Q_NUM = re.compile(r"\bhow (tall|high|many|much|long|old|big|deep|wide)\b|\b(elevation|height|"
                    r"population|area|altitude|depth|length|gdp|distance|temperature|weight|diameter)\b|"
                    r"\bin (meters|metres|feet|km|kilometers|kilometres|miles|pounds|kg)\b", re.I)
_Q_NAME = re.compile(r"\bwho\b|\bwhich (country|city|person|team|mountain|river|company|state|nation|"
                     r"king|queen|president|director|author|writer|painter|actor|film|movie|band)\b|"
                     r"\bwhat (is |was )?(the )?(capital|name|city|mountain|country|river|currency|peak|"
                     r"lake|ocean|sea|continent|language)\b|\bname (the|of)\b|"
                     r"\b(tallest|highest|largest|longest|biggest|oldest) (mountain|peak|city|river|lake|"
                     r"building|country|state|island)\b", re.I)


def expected_type(subq):
    """Infer the TYPE of answer a sub-question demands, from its interrogative shape. Order matters:
    a 'when'/'what year' question wins over an embedded number cue."""
    q = subq or ""
    if _Q_YEAR.search(q):
        return "year"
    if _Q_NUM.search(q):
        return "number"
    if _Q_NAME.search(q):
        return "name"
    return "any"


_BARE_MEASURE = re.compile(r"^[^A-Za-z]*\d[\d,\.\s]*"
                           r"(ft|feet|m|meters|metres|km|kilometers|mi|miles|%|°|"
                           r"million|billion|thousand)?[^A-Za-z]*$", re.I)


def _type_ok(ans, etype):
    """Does the answer's SHAPE match the demanded type? Cheap structural check, no model call."""
    a = (ans or "").strip()
    if not a:
        return False
    has_alpha = bool(re.search(r"[A-Za-z]{3,}", a))
    if etype == "name":          # a name needs letters AND must not be a bare measurement
        return has_alpha and not _BARE_MEASURE.match(a)
    if etype == "year":
        return bool(re.search(r"\b\d{3,4}\b", a))
    if etype == "number":
        return bool(re.search(r"\d", a))
    return True


# Disambiguators keyed to the relational VERB/role in the question — they foreground the asked-for
# relation so the re-query's snippets center the right entity (generalizes; no answer is injected).
# NOTE: deliberately do NOT add place words like "venue/location" to "hosted" — they pull the host
# CITY (Sochi) when the question asked for the host COUNTRY (Russia). Subtype safety, learned the hard way.
_DISAMBIG = [
    (re.compile(r"\bwon\b|\bwinner\b|\bchampion", re.I), "winner champion final defeated result"),
    (re.compile(r"\bhosted\b|\bhost\b", re.I), "host country"),
    (re.compile(r"\bcapital\b", re.I), "capital city"),
    (re.compile(r"\b(tallest|highest) (mountain|peak)\b", re.I), "highest peak name summit"),
    (re.compile(r"\bdirected\b|\bdirector\b", re.I), "film director"),
    (re.compile(r"\b(wrote|author|novel|book)\b", re.I), "author wrote"),
]


def _sharpen_query(subq):
    extra = " ".join(v for rx, v in _DISAMBIG if rx.search(subq))
    return (subq + " " + extra).strip() if extra else subq


# The SUBTYPE the question demands ("which COUNTRY", "the tallest MOUNTAIN") — the safety rail that
# stops a flip from swapping a correct COUNTRY for a same-event CITY.
_HEADNOUN = re.compile(r"\b(?:which|what)\s+(country|city|nation|state|province|mountain|peak|river|"
                       r"lake|island|team|club|company|person|king|queen|president|director|author|"
                       r"writer|painter|actor|film|movie|band|currency|language)\b|"
                       r"\b(tallest|highest|largest|longest|biggest)\s+(mountain|peak|city|river|lake|"
                       r"island|building|country)\b", re.I)


def _head_noun(subq):
    m = _HEADNOUN.search(subq or "")
    if not m:
        return ""
    return (m.group(1) or m.group(3) or "").lower()


def extract_typed(subq, text, etype):
    """extract_answer, but the prompt is constrained to the demanded answer type — turns a fuzzy
    'pull something out' into 'pull a NAME / a YEAR / a NUMBER out', which is what fixes the type swap."""
    hint = {"name": " Reply with ONLY the NAME (a proper noun like a place or person) — NOT a number, "
                     "date, or measurement.",
            "number": " Reply with ONLY the number (include the unit if there is one).",
            "year": " Reply with ONLY the 4-digit year."}.get(etype, "")
    return extract_answer((subq + hint) if hint else subq, text)


def _reforage(subq, etype, query=None):
    """Forage the fact again from a (possibly sharpened) query, with type-constrained extraction."""
    res = web_search(query or subq)
    if not res:
        return "", ""
    blob = "\n".join(f"- {r['title']}: {r['content']}" for r in res if r["content"])
    ans = extract_typed(subq, blob, etype) if blob else ""
    return ans, (res[0]["url"] if res else "")


def _verify_pick(subq, a, b, noun):
    """Tie-breaker faculty: two candidates disagree → a small model picks the one that EXACTLY answers
    the question. Default-KEEP biased (only flips on a clear B), and primed on the required SUBTYPE so
    it won't trade a correct COUNTRY for a same-event CITY. ONE cheap token."""
    need = f"The answer must be a {noun}. " if noun else ""
    try:
        out = ollama_chat(DOG_MODEL, [
            {"role": "system", "content": "You decide which candidate EXACTLY answers the question. "
             f"{need}Beware closely-related-but-wrong answers: the HOST vs the WINNER of an event, a "
             "CITY vs its COUNTRY, a measurement vs a name. Prefer A unless B is clearly the better, "
             "correct-type answer. Reply with ONLY the single letter A or B."},
            {"role": "user", "content": f"QUESTION: {subq}\nA: {a}\nB: {b}\n"
             f"Which one is the correct {noun or 'answer'} for the question? Reply A or B."}],
            as_json=False, num_predict=4, timeout=30, temperature=0).strip().upper()
    except Exception:
        return a
    return b if out.startswith("B") else a


def critique_fact(subq, candidate, src):
    """Run the CRITIC over a foraged (candidate, src). Returns a possibly-corrected (answer, source).
    Two passes: (1) TYPE GUARD — if the answer's shape is wrong for the question, re-forage with a
    type-constrained extraction; (2) SEMANTIC TRIANGULATION — for name-type facts, re-forage with a
    verb-sharpened query and, if the two answers disagree, let the verifier pick. Verb-sharpened
    re-query brings in NEW evidence, which is why it breaks errors that persist on the same page."""
    etype = expected_type(subq)
    if not candidate:
        return candidate, src
    # (1) TYPE GUARD — deterministic. Fixes 'tallest mountain' → '492 ft'.
    if not _type_ok(candidate, etype):
        alt, asrc = _reforage(subq, etype, query=_sharpen_query(subq))
        if alt and _type_ok(alt, etype):
            print(f"  critic: type-fix [{etype}] {candidate!r} → {alt!r}", flush=True)
            _tc("🧐", f"critic: wrong type — fixed “{candidate[:24]}” → “{alt[:24]}”")
            return alt, asrc or src
    # (2) SEMANTIC TRIANGULATION — name-type WITH an identifiable subtype only (the head noun is the
    # safety rail: it stops a flip from swapping a correct COUNTRY for a same-event CITY). Fixes
    # host-vs-winner without the Russia→Sochi regression.
    noun = _head_noun(subq)
    if etype == "name" and noun:
        sharper = _sharpen_query(subq)
        if sharper.lower() != (subq or "").lower():
            alt, asrc = _reforage(subq, etype, query=sharper)
            if alt and _type_ok(alt, etype) and alt.strip().lower() != candidate.strip().lower():
                winner = _verify_pick(subq, candidate, alt, noun)
                if winner == alt:
                    print(f"  critic: semantic-fix [{noun}] {candidate!r} → {alt!r}", flush=True)
                    _tc("🧐", f"critic: wrong {noun} — corrected “{candidate[:20]}” → “{alt[:20]}”")
                    return alt, asrc or src
    return candidate, src


# ════════════════════════════════════════════════════════════════════════════════════════════════
# URL GROUNDING — a deterministic primitive (thesis: never let the model COMPOSE a value that can be
# COPIED). A 3b reliably extracts facts but FABRICATES urls: asked for a LinkedIn profile it "cleans"
# the real slug `/in/melissa-calvino-20476a93` into a plausible-but-fake `/in/melissa-calvino/`; asked
# for a blog it invents `anthropic.com/blog/2026-04-22-…`. A URL is never the model's to write — it
# must be copied verbatim from a real search result. So: any url in an answer is REPLACED by the
# closest REAL retrieved url (same host + best path overlap), and url-seeking goals are backfilled
# with the top real result if the model emitted none.
# ════════════════════════════════════════════════════════════════════════════════════════════════
_URL_RE = re.compile(r"https?://[^\s)\]}>\"']+", re.I)
_WANTS_URL = re.compile(r"\b(url|link|profile (page|url)?|linkedin|github (repo|url)|website|web ?site|"
                        r"homepage|page url|the link|web address)\b", re.I)


def wants_url(goal):
    return bool(_WANTS_URL.search(goal or ""))


def _host(u):
    try:
        return urllib.parse.urlparse(u).netloc.replace("www.", "").lower()
    except Exception:
        return ""


def _closest_real(fake, reals):
    """Pick the real URL closest to a (fabricated) one: same host wins, then most shared path tokens."""
    if not reals:
        return fake
    fh = _host(fake)
    ftok = set(re.split(r"[/\-_.?=&]+", (fake or "").lower()))
    same_host = [r for r in reals if _host(r) == fh] or reals
    return max(same_host, key=lambda r: len(ftok & set(re.split(r"[/\-_.?=&]+", r.lower()))))


def ground_urls(goal, answer, results):
    """Replace any model-emitted URL with the closest REAL retrieved URL; backfill for url-seeking goals.
    Returns the corrected answer string (unchanged when there are no urls and the goal doesn't want one)."""
    reals = [r["url"] for r in (results or []) if r.get("url")]
    a = answer or ""
    fakes = _URL_RE.findall(a)
    if fakes:
        for f in fakes:
            real = _closest_real(f, reals)
            if real and real != f:
                print(f"  ground: {f} → {real}", flush=True)
                a = a.replace(f, real)
        return a
    if wants_url(goal) and reals:               # model gave NO url for a url-seeking goal — give the real top
        print(f"  ground: backfilled top result {reals[0]}", flush=True)
        return (a + ("  " if a else "") + reals[0]).strip()
    return a


def _url_status(url):
    """Actual HTTP status for a URL (HEAD, then GET fallback). 0 on DNS/connection failure. This is the
    harness REALLY going to the page — the proof a cited link exists, not a guess from the model."""
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method,
                                         headers={"User-Agent": "Mozilla/5.0 (tama-verify)"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return getattr(r, "status", r.getcode())
        except urllib.error.HTTPError as e:
            return e.code            # 403/404/410… a real server verdict
        except Exception:
            continue
    return 0                         # DNS/connection failure → treat as dead/fabricated


def _url_trustworthy(status):
    """A status that proves the URL is a REAL page. 200–399 = live; 401/403/429 = real but bot-blocked
    (keep — the page exists). 0/404/410 = fabricated or dead (reject)."""
    return status not in (0, 404, 410, 451)


def verify_urls_final(goal, answer):
    """MANDATORY OUTPUT GATE (the user's demand: never present a fabricated link). Every URL in the final
    answer is HTTP-verified by actually hitting it. A dead/fabricated URL (404/410/DNS-fail) is replaced
    by the closest REAL retrieved result for the goal, or stripped if none fits. Live & blocked-but-real
    URLs pass untouched. Runs only when the answer contains a URL → zero cost on fact answers."""
    a = answer or ""
    urls = _URL_RE.findall(a)
    if not urls:
        return a
    reals = [r["url"] for r in web_search(goal, n=8)]
    live_reals = None                                        # computed lazily, and only once
    for u in urls:
        u_clean = u.rstrip(".,);]")
        if any(_norm(u_clean) == _norm(r) for r in reals):   # exactly what search returned → trust it
            continue
        status = _url_status(u_clean)
        if _url_trustworthy(status):
            continue
        if live_reals is None:                               # keep top-ranked order; verify each is live
            live_reals = [r for r in reals if _url_trustworthy(_url_status(r))]
        # prefer a same-host live result, else the TOP-ranked live result (best citation, not a token match)
        same_host = [r for r in live_reals if _host(r) == _host(u_clean)]
        repl = same_host[0] if same_host else (live_reals[0] if live_reals else "")
        if repl and _norm(repl) != _norm(u_clean):
            print(f"  verify: dead URL ({status}) {u_clean} → real {repl}", flush=True)
            a = a.replace(u, repl)
        else:
            print(f"  verify: stripped unverifiable URL ({status}) {u_clean}", flush=True)
            a = a.replace(u, "[no verified source found]")
    return a


def _read_page(page, url, visited):
    """Navigate and return the page's body text (''+on failure)."""
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        visited.add(_norm(url))
        _tc("📖", f"opened {_host(url)}")
        try:
            page.wait_for_load_state("networkidle", timeout=6000)
        except Exception:
            pass
        stream(page)                                   # show the page the moment it opens (live view)
        return page.evaluate(BODYTEXT_JS) or ""
    except Exception:
        return ""


def _forage(page, subq, visited, n, deep_pages):
    """ONE foraging pass over `n` search results: read the snippet blob first (grounded), then open up to
    `deep_pages` of the top results and verify on the real page. Returns (answer, source) or ('', src).
    Every answer is GROUNDED in retrieved text — never the model's memory."""
    results = web_search(subq, n=n)
    src = results[0]["url"] if results else ""
    if not results:
        return "", ""
    blob = "\n".join(f"- {r['title']}: {r['content']}" for r in results if r["content"])
    got = extract_answer(subq, blob) if blob else ""
    if got and grounded_in(got, blob):                 # the answer is ACTUALLY in the retrieved snippets
        _tc("💡", f"confirmed in the snippets: “{got[:48]}”")
        return got, src
    if got:
        _tc("🧠", f"“{got[:32]}” isn’t in the results — not trusting memory, opening pages")
    else:
        _tc("📄", "snippets didn’t answer — opening the top results")
    for r in results[:deep_pages]:                     # verify on the real pages, in scent order
        if _norm(r["url"]) in visited:
            continue
        ptext = _read_page(page, r["url"], visited)
        pgot = extract_answer(subq, ptext) if ptext else ""
        if pgot and grounded_in(pgot, ptext, blob):    # verified against the real page (or the snippets)
            _tc("✅", f"verified on {_host(r['url'])}: “{pgot[:40]}”")
            return pgot, r["url"]
        if pgot:
            _tc("🚫", f"“{pgot[:24]}” not in {_host(r['url'])} — refusing memory")
    return "", src


def fetch_fact(page, subq, visited):
    """The SCOUT: forage ONE fact for a sub-question, SNIPPET-FIRST. Escalates on a miss instead of giving
    up: a FOCUSED pass (small, high-signal blob — best for a 2 GB model) and, only if that comes up empty
    or ungrounded, a WIDER pass (more results, more pages) before falling back to Wikipedia. Every answer
    is grounded in retrieved text — never the model's memory. Returns '' on a real miss."""
    ans, src = _forage(page, subq, visited, SEARCH_N, deep_pages=1)
    if ans:
        return critique_fact(subq, ans, src)
    _tc("🔭", f"widening the net to {SEARCH_N_WIDE} results")
    ans, src = _forage(page, subq, visited, SEARCH_N_WIDE, deep_pages=3)
    if ans:
        return critique_fact(subq, ans, src)
    wu = wiki_top(subq)                                 # last resort: a Wikipedia page (still grounded)
    if wu and _norm(wu) not in visited:
        _tc("📚", "still nothing — trying a Wikipedia page")
        wt = _read_page(page, wu, visited)
        wg = extract_answer(subq, wt) if wt else ""
        if wg and grounded_in(wg, wt):
            return critique_fact(subq, wg, wu)
    return "", src


def _favicon(url):
    try:
        host = urllib.parse.urlparse(url).netloc
        return f"https://{host}/favicon.ico" if host else ""
    except Exception:
        return ""


def solve_chain(page, sh, goal, visited):
    """ORCHESTRATOR: decompose → forage each hop, carrying answers forward. Returns the final answer,
    or None to fall back to the dog loop (single-hop, decompose failed, or a hop came up empty).
    Publishes the live chain to sh.chain every transition so the GLASS BRAIN board animates it."""
    steps = decompose(goal)
    if not steps or len(steps) < 2:
        return None
    print(f"  multi-hop plan ({len(steps)} hops): {steps}", flush=True)
    _tc("🧩", f"split the question into {len(steps)} steps")
    t0 = time.time()
    hops = [{"i": i, "q": tmpl, "answer": "", "source": "", "favicon": "", "state": "pending",
             "by": "Scout", "trace": []}
            for i, tmpl in enumerate(steps, 1)]

    def emit(status="running", final=""):
        with sh.lock:
            sh.chain = {"goal": goal, "model": DOG_MODEL, "kind": "multi", "status": status,
                        "plan": steps, "hops": hops, "final": final,
                        "trace": list(_TRACE), "elapsed": round(time.time() - t0, 1)}
        write_state(sh, url=(page.url if not page.is_closed() else ""))

    emit()
    answers = []
    for h in hops:
        subq = _subst(h["q"], answers)
        h["q"], h["state"] = subq, "active"
        mark = len(_TRACE)                                # remember where this hop's tool calls begin
        _tc("🐾", f"hop {h['i']}: {subq[:60]}")
        with sh.lock:
            sh.dog_action = f"hop {h['i']}/{len(hops)}: {subq[:90]}"
        update_pet(page, f"hop {h['i']}/{len(hops)} 🐾 {subq[:48]}", None)
        emit()
        fact, src = fetch_fact(page, subq, visited)
        h["source"] = src or (page.url if not page.is_closed() else "")
        h["favicon"] = _favicon(h["source"])
        print(f"  hop {h['i']}: {subq}  →  {fact[:80] or '(miss)'}", flush=True)
        h["trace"] = _trace_since(mark)                  # the exact tool calls + decisions for this hop
        if not fact:
            h["state"] = "miss"
            _tc("🚧", f"hop {h['i']} came up empty — handing the whole case to the dog")
            h["trace"] = _trace_since(mark)
            emit(status="failed")
            return None                                  # a hop failed → let the dog try the whole thing
        h["answer"], h["state"] = fact, "done"
        answers.append(fact)
        emit()
    emit(status="done", final=answers[-1])
    return answers[-1]


GIANT_MODEL = os.environ.get("TAMA_GIANT_MODEL", "llama3.1:8b")


def race_giant(sh, goal):
    """RACE THE GIANT: a bigger model answers the SAME question from FROZEN MEMORY (no internet) while
    the pet browses live. The point isn't speed — it's that the pet is GROUNDED in the live web (and
    free, offline, no API key) where the giant can only guess from stale training. Runs in its own
    thread; writes sh.giant for the /brain board's right-hand panel."""
    t0 = time.time()
    with sh.lock:
        sh.giant = {"model": GIANT_MODEL, "answer": "", "elapsed": 0.0, "state": "thinking"}
    write_state(sh)
    try:
        ans = ollama_chat(GIANT_MODEL,
            [{"role": "system", "content": "You have NO internet access. Answer the question in ONE short "
              "line using ONLY your own memory. If you are unsure, still give your single best guess."},
             {"role": "user", "content": goal}],
            as_json=False, num_predict=80, timeout=180, temperature=0)
        ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()
    except Exception as e:
        ans = f"(the giant stumbled: {e.__class__.__name__})"
    with sh.lock:
        sh.giant = {"model": GIANT_MODEL, "answer": ans[:200] or "(no answer)",
                    "elapsed": round(time.time() - t0, 1), "state": "done"}
    write_state(sh)


SKEPTIC_MODEL = os.environ.get("TAMA_SKEPTIC_MODEL", GIANT_MODEL)   # a DIFFERENT, stronger verifier


def skeptic_check(page, goal, answer, visited):
    """THE SKEPTIC (pack role): grounds the pack's answer in a real page and tries to REFUTE it. Opens
    the top result for the goal, reads it, and asks: does this page SUPPORT '{answer}'? If not, it
    returns the answer the page actually supports — so the pack can self-heal (catch the 3b's '3.16'
    and correct it to '3.14'). Uses a DIFFERENT, larger model (the 8b 'elder') than the Scouts so it
    adds independent signal instead of reproducing the small model's mistake. Returns a dict; never raises."""
    try:
        results = web_search(goal)
        target = results[0]["url"] if results else wiki_top(goal)
        text = ""
        if target:
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            visited.add(_norm(target))
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            stream(page)                               # show the Skeptic's page as it double-checks
            text = page.evaluate(BODYTEXT_JS) or ""
        if not text:
            return {"by": "Skeptic", "state": "done", "verdict": "unchecked",
                    "note": "couldn't reach a source to double-check"}
        out = ollama_chat(SKEPTIC_MODEL,
            [{"role": "system", "content": "You are a meticulous fact-checker. You are given a web page, a "
              "QUESTION, and a PROPOSED ANSWER. Decide if the page supports the proposed answer."},
             {"role": "user", "content": f"QUESTION: {goal}\nPROPOSED ANSWER: {answer}\n\nPAGE TEXT:\n{text[:1500]}"
              "\n\nIf the page supports the proposed answer, reply EXACTLY: SUPPORTED. Otherwise reply "
              "EXACTLY: SUSPECT: <the correct answer in 1-5 words, no explanation>"}],
            as_json=False, num_predict=40, timeout=90, temperature=0).strip()
        if out.upper().startswith("SUPPORTED"):
            return {"by": "Skeptic", "state": "done", "verdict": "verified",
                    "note": "checked against the source — holds up", "source": target}
        raw = out.split(":", 1)[1] if ":" in out else out
        correction = (raw.splitlines()[0] if raw.strip() else "").strip()    # first line only…
        if len(correction) > 40 or correction.count(" ") > 6:                # …and only if it's concise
            correction = ""
        return {"by": "Skeptic", "state": "done", "verdict": "suspect",
                "note": (f"the source reads more like: {correction}" if correction
                         else "the source doesn't clearly back this"), "correction": correction, "source": target}
    except Exception as e:
        return {"by": "Skeptic", "state": "done", "verdict": "unchecked", "note": f"({e.__class__.__name__})"}


# Well-known names that collide with a similarly-named site. Bias the hunt toward the CANONICAL domain
# so "Hacker News" resolves to news.ycombinator.com, not thehackernews.com. Extend as collisions surface.
_CANONICAL = {"hacker news": "news.ycombinator.com", "hackernews": "news.ycombinator.com",
              " hn ": "news.ycombinator.com", "show hn": "news.ycombinator.com",
              "ask hn": "news.ycombinator.com", "y combinator": "ycombinator.com"}


def _canonical_domain(query):
    q = f" {(query or '').lower()} "
    for alias, dom in _CANONICAL.items():
        if alias in q:
            return dom
    return ""


def find_info(page, sh, query, visited):
    """THE DOG FINDS STUFF on the internet, backed by a local LLM. Strategy, narrated live to the board:
      1) Is it ALREADY on this page? (the insight — maybe we don't need to search at all)
      2) A free local web search (SearXNG, the cheap 'google' equivalent) — read the result snippets.
      3) Go RESULT BY RESULT: open each hit and check its actual page until the info is really there.
      4) A Wikipedia-style fallback.
    Each move is a card on the /brain board. Returns (answer, source_url); ('','') if the trail is cold."""
    t0 = time.time()
    steps = []

    def emit(status="running", final=""):
        # give each step (card) its slice of the tool-call trace — between its mark and the next step's
        for i, s in enumerate(steps):
            lo = s.get("_mark", 0)
            hi = steps[i + 1].get("_mark", len(_TRACE)) if i + 1 < len(steps) else len(_TRACE)
            s["trace"] = list(_TRACE[lo:hi])
        with sh.lock:
            sh.chain = {"goal": query, "model": DOG_MODEL, "kind": "find", "status": status,
                        "plan": [], "hops": steps, "final": final,
                        "trace": list(_TRACE), "elapsed": round(time.time() - t0, 1)}
        write_state(sh, url=(page.url if not page.is_closed() else ""))

    def add(label, by):
        steps.append({"i": len(steps) + 1, "q": label, "answer": "", "source": "", "favicon": "",
                      "state": "active", "by": by, "_mark": len(_TRACE), "trace": []})
        emit()
        return steps[-1]

    def domain(u):
        try:
            return urllib.parse.urlparse(u).netloc.replace("www.", "") or u[:30]
        except Exception:
            return u[:30]

    def page_text(url, fast=False, full=False):
        try:
            # full deep-reads get a bounded load (so a hanging doc page can't blow 60s); plain reads keep 30s.
            page.goto(url, wait_until="domcontentloaded", timeout=15000 if (fast or full) else 30000)
            visited.add(_norm(url))
            if not fast:
                try:
                    page.wait_for_load_state("networkidle", timeout=3000 if full else 6000)
                except Exception:
                    pass
            stream(page)                               # show each opened page live as the dog reads it
            return page.evaluate(FULLTEXT_JS if full else BODYTEXT_JS) or ""
        except Exception:
            return ""

    # 1) THIS PAGE — maybe the answer is already in front of the dog's nose
    cur = page.url if not page.is_closed() else ""
    if cur and cur != "about:blank" and not is_listing(cur):
        s = add("Is it already on this page?", "Sniffer")
        update_pet(page, "let me check this page first… 🐾", None)
        try:
            got = extract_answer(query, page.evaluate(BODYTEXT_JS) or "")
        except Exception:
            got = ""
        s.update({"source": cur, "favicon": _favicon(cur), "answer": got or "not on this page",
                  "state": "done" if got else "miss"})
        emit()
        if got:
            sit_by_answer(page, got, f"it was right here! 🦴 {got[:50]}")
            emit("done", got)
            return got, cur

    # 2) SEARCH — a free local web search; the answer is often already in the snippets
    s = add("Search the web 🔍", "Scout")
    update_pet(page, f"searching the web for “{query[:30]}”… 🐾", None)
    results = web_search(query)
    canon = _canonical_domain(query)              # known-collision site (e.g. Hacker News → ycombinator)
    if canon and results:                         # float canonical-domain hits to the top, before extraction
        cres = [r for r in results if canon in _host(r["url"])]
        if cres:
            results = cres + [r for r in results if r not in cres]
    snip = ""
    if results:
        blob = "\n".join(f"- {r['title']}: {r['content']}" for r in results if r["content"])
        snip = extract_answer(query, blob) if blob else ""
        if snip and not wants_url(query) and not grounded_in(snip, blob):
            _tc("🧠", f"“{snip[:32]}” isn’t in the results — discarding it (won’t answer from memory)")
            snip = ""                                   # not in the snippets → don't trust the model's memory
        elif snip:
            snip = ground_urls(query, snip, results)    # never trust a model-written URL
            _tc("💡", f"confirmed in the snippets: “{snip[:40]}”")
        s.update({"answer": snip or f"{len(results)} results — checking them", "state": "done"})
        emit()
    else:
        s.update({"answer": "no results", "state": "miss"})
        emit()

    # 2b) DEEPEN + FORAGE (multi-attempt) — the cure for BOTH failure modes the scattered web exposes:
    #   (a) a plausible-but-wrong DISTRACTOR ranks high in snippets, and
    #   (b) the OFFICIAL source doesn't even rank top for the raw question.
    # So: rank candidates by scent, OPEN authoritative pages and read them WHOLE with grounded extraction;
    # if none of the original results is the right authoritative source, REFORMULATE toward official docs
    # ("<entity> documentation …") and try those. Trust an authoritative page over the snippet. This is
    # the forager — it keeps trying different pages/queries until a trustworthy page actually answers.
    if results and not wants_url(query):
        terms = _entity_terms(query)
        ranked = sorted(results, key=lambda r: _authority_score(r["url"], terms), reverse=True)
        if canon:                                  # a known canonical source is authoritative by definition
            cpref = [r for r in ranked if canon in _host(r["url"])]
            ranked = cpref + [r for r in ranked if r not in cpref] if cpref else ranked
        top = ranked[0]
        _force = bool(canon and canon in _host(top["url"]))   # always deep-read the canonical page
        if _norm(top["url"]) not in visited and (_force or _authority_score(top["url"], terms) > 0):
            url = top["url"]
            s2 = add(f"Read the source: {domain(url)} 📖", "Reader")
            s2.update({"source": url, "favicon": _favicon(url)})
            update_pet(page, f"reading {domain(url)} in full… 🐾", None)
            emit()
            # read the page WHOLE (FULLTEXT, so an answer past char 1100 is visible), locate the on-topic
            # section, extract; reject confabulated numbers. Fall back to the plain snippet-tuned extractor.
            _tc("📖", f"deep-reading the authoritative source: {domain(url)}")
            _ptext = page_text(url, full=True)
            deep = extract_grounded(query, _ptext) or extract_answer(query, _ptext[:1600])
            if deep:
                deep = ground_urls(query, deep, results)
            authoritative = _is_authoritative(url, terms)
            s2.update({"answer": deep or "not on this page", "state": "done" if deep else "miss"})
            emit()
            if deep and (authoritative or not snip):     # trust the page over a snippet when it's the right source
                _tc("✅", f"confirmed on {domain(url)}: “{deep[:48]}”")
                sit_by_answer(page, deep, f"confirmed on {domain(url)} 🦴")
                emit("done", deep)
                return deep, url
    if snip:                                             # snippet answer stands if no page-grounded one found
        emit("done", snip)
        return snip, results[0]["url"]

    # 3) RESULT BY RESULT — open each hit and read the real page until the info is actually there. The
    # pool starts FOCUSED (SEARCH_N) and WIDENS once exhausted with no answer (forage harder before quitting).
    gates_seen = []
    pool = list(results)
    seen_urls = {_norm(x["url"]) for x in pool}
    widened = False
    opened = 0
    ri = 0
    while ri < len(pool):
        r = pool[ri]
        ri += 1
        if ri >= len(pool) and not widened:              # ran out of focused results → widen the net once
            widened = True
            _tc("🔭", f"widening the net to {SEARCH_N_WIDE} results")
            for w in web_search(query, n=SEARCH_N_WIDE):
                if _norm(w["url"]) not in seen_urls:
                    pool.append(w); seen_urls.add(_norm(w["url"]))
        if _norm(r["url"]) in visited:
            continue
        if opened >= 10:                                 # safety cap: don't open an unbounded number of pages
            _tc("🛑", "checked enough pages — stopping the search")
            break
        s = add(f"Check: {domain(r['url'])}", "Scout")
        s.update({"source": r["url"], "favicon": _favicon(r["url"])})
        update_pet(page, f"sniffing {domain(r['url'])}… 🐾", None)
        emit()
        _tc("📖", f"opened {domain(r['url'])}")
        opened += 1
        txt = page_text(r["url"])
        cur = page.url if not page.is_closed() else r["url"]
        try:
            pw = page.evaluate(PWFIELDS_JS) or 0
        except Exception:
            pw = 0
        gs = gate_status(r["url"], cur, txt, pw)
        if gs in ("gated", "blocked"):                   # a wall — don't mine login chrome
            gates_seen.append(domain(r["url"]))
            _tc("🔒", f"{domain(r['url'])} is {gs} (login/paywall) — staying out")
            s.update({"answer": "🔒 gated — staying out", "state": "miss"})
            emit()
            continue
        got = extract_answer(query, txt)
        if got and not wants_url(query) and not grounded_in(got, txt):
            _tc("🚫", f"“{got[:28]}” not in {domain(r['url'])} text — refusing memory, moving on")
            got = ""                                   # the answer isn't on the page → don't trust memory
        if got:
            got = ground_urls(query, got, results)     # never trust a model-written URL
        s.update({"answer": got or "not here", "state": "done" if got else "miss"})
        emit()
        if got:
            _tc("✅", f"found it on {domain(r['url'])}: “{got[:48]}”")
            sit_by_answer(page, got, f"found it on {domain(r['url'])}! 🦴")
            emit("done", got)
            return got, r["url"]

    # 4) WIKIPEDIA-style fallback
    wu = wiki_top(query)
    if wu and _norm(wu) not in visited:
        s = add("Try a Wikipedia-style page", "Scout")
        s.update({"source": wu, "favicon": _favicon(wu)})
        emit()
        got = extract_answer(query, page_text(wu))
        s.update({"answer": got or "not here", "state": "done" if got else "miss"})
        emit()
        if got:
            sit_by_answer(page, got, f"found it! 🦴 {got[:50]}")
            emit("done", got)
            return got, wu

    # URL-SEEKING BACKFILL — the goal explicitly wants a link and we DID retrieve real results, but
    # extraction whiffed. Returning the top REAL result url beats whiffing into a hedge (or letting the
    # free-roam loop fabricate one). The url is real by construction — copied, never composed.
    if wants_url(query) and results:
        top = results[0]["url"]
        emit("done", top)
        return top, top

    # DRIVEN BACK TO THE GATE — we kept landing on login/paywall pages and nothing public answered.
    # Stay at the gate and tell the user honestly instead of failing blank or fabricating.
    if gates_seen:
        rep = gate_report(gates_seen[0], _what_to_find(query), "gated")
        emit("done", rep)
        return rep, ""

    emit("failed", "")
    return "", ""


# ── FIND A PAGE/SITE (not a fact) ────────────────────────────────────────────────────────────────
_PAGE_INTENT = re.compile(
    r"\b(official (page|site|website)|the (page|site|website|homepage) (for|of)|"
    r"(web ?site|homepage|home page|url|link) (for|of|to)|find (me )?(the )?\w+.*\b(site|website|page|homepage)|"
    r"go to .*\b(site|website|homepage)|what'?s? the (site|website|url) (for|of))\b", re.I)
_STOP = {"find", "get", "go", "to", "open", "the", "official", "page", "site", "website", "webpage",
         "homepage", "home", "for", "of", "url", "link", "please", "me", "a", "an", "is", "what",
         "s", "com", "www", "their", "its"}
_NONOFFICIAL = re.compile(
    r"(wikipedia\.org|wikidata|fandom\.|facebook\.com|linkedin\.com|twitter\.com|x\.com|instagram\.com|"
    r"youtube\.com|crunchbase\.com|bloomberg\.|reddit\.com|pinterest\.|tiktok\.com|apps\.apple\.com|"
    r"play\.google\.com|glassdoor\.|indeed\.|yelp\.|medium\.com)", re.I)


def looks_like_find_page(query):
    return bool(_PAGE_INTENT.search(query or ""))


# Goal explicitly names a platform → (host, preferred-path-fragment). Used to short-circuit find_page
# to an in-platform result instead of penalizing the platform as a non-official domain.
_PLATFORMS = [
    (re.compile(r"\blinked ?in\b", re.I), ("linkedin.com", "/in/")),
    (re.compile(r"\bgithub\b", re.I), ("github.com", "")),
    (re.compile(r"\b(twitter|tweet|x\.com)\b", re.I), ("twitter.com", "")),
    (re.compile(r"\binstagram\b", re.I), ("instagram.com", "")),
    (re.compile(r"\bfacebook\b", re.I), ("facebook.com", "")),
    (re.compile(r"\byoutube\b", re.I), ("youtube.com", "")),
    (re.compile(r"\bred ?dit\b", re.I), ("reddit.com", "")),
    (re.compile(r"\btiktok\b", re.I), ("tiktok.com", "")),
]


def _named_platform(query):
    for rx, spec in _PLATFORMS:
        if rx.search(query or ""):
            return spec
    return None


def classify_reply(text):
    """When the dog has just presented a page and the human talks back: are they confirming (yes),
    rejecting+refining (no / 'it's a USA company'), or asking for something brand-new?"""
    t = (text or "").strip().lower()
    if re.match(r"^(yes|yep|yeah|yup|correct|right|perfect|exactly|good|great|👍|that'?s? ?(it|the one|right))\b", t):
        return "yes"
    if re.match(r"^(no|nope|nah|not|wrong|isn'?t|nuh)\b", t):
        return "refine"
    if looks_like_find_page(t):                          # a brand-new "find the site of X" request
        return "new"
    if re.search(r"\b(usa|u\.s|america|american|uk|britain|british|europe|canad|australia|instead|i mean|"
                 r"rather|actually|the (us|usa|uk|american|british) one|not (that|this|the))\b", t):
        return "refine"
    return "new"


# Deterministic country signal — a .co.za site is NOT a USA company's home (the "membrane" lesson:
# assert only what's deterministically true rather than trusting the small model's vibe).
def _country_adjust(constraints):
    c = " ".join(constraints).lower()
    if re.search(r"\b(usa|u\.s|america|american|united states)\b", c):
        return ([".co.za", ".co.uk", ".com.au", ".co.in", ".in", ".de", ".fr", ".nl", ".co.nz", ".ie", ".eu"],
                [".com", ".us", ".io", ".co"])
    if re.search(r"\b(uk|britain|british|england)\b", c):
        return ([".co.za", ".com.au", ".co.in", ".us"], [".co.uk", ".uk", ".com"])
    if re.search(r"\b(south africa|za)\b", c):
        return ([".us", ".co.uk", ".com.au"], [".co.za", ".africa"])
    if re.search(r"\b(australia|aussie)\b", c):
        return ([".co.za", ".co.uk", ".us"], [".com.au", ".au"])
    return ([], [])


def _entity_terms(query):
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]{2,}", query or "") if w.lower() not in _STOP]


# ════════════════════════════════════════════════════════════════════════════════════════════════
# SCENT + AUTHORITY — Information Foraging primitives (thesis H4: rank the frontier by predicted scent,
# don't traverse blind). For a SCATTERED-WEB fact the answer lives on the AUTHORITATIVE page (official
# docs/the project repo/the entity's own site), but a plausible-but-wrong DISTRACTOR often ranks higher
# in snippets ("page.goto timeout is 30000" vs the real "0/no timeout"; "Plausible uses Postgres" vs the
# real "ClickHouse"). So: rank results by authority, OPEN the top authoritative page, read it whole, and
# TRUST that page over the snippet — the cure for distractor-susceptibility a snippet-first crawler has.
# ════════════════════════════════════════════════════════════════════════════════════════════════
_DOC_HOSTS = re.compile(r"(^docs\.|\.readthedocs\.io|developer\.mozilla\.org|^github\.com|"
                        r"\.github\.io|^pkg\.go\.dev|^docs\.rs|man7\.org|^www\.kernel\.org)", re.I)
_LOW_AUTHORITY = re.compile(r"(quora\.com|pinterest\.|w3schools\.com|geeksforgeeks\.org|"
                            r"medium\.com|tutorialspoint\.com|programiz\.com|realpython\.com|"
                            r"brightdata\.com|scrapeops\.io)", re.I)
# Generic tech words are NOT distinctive entity names — "python" in realpython.com must NOT make a
# third-party tutorial look like the official source (that pre-empts reformulating to the real docs).
_GENERIC_TERMS = {"python", "java", "javascript", "js", "node", "web", "app", "api", "code", "github",
                  "git", "programming", "software", "library", "default", "page", "file", "command",
                  "data", "server", "http", "html", "css", "linux", "windows", "docker", "cloud"}


def _specific_terms(terms):
    """The DISTINCTIVE entity tokens — drop generic tech words so 'requests'/'playwright'/'ruff' carry the
    signal, not 'python'/'github'/'web'. This is what lets authority-matching find the project's OWN site."""
    return [t for t in terms if len(t) > 2 and t not in _GENERIC_TERMS]


def _authority_score(url, terms):
    """Predicted information scent of a result for a fact goal. The entity's name IN THE HOST dominates
    (a project's own domain is the source of truth), THEN official-doc hosts; content farms rank lowest.
    Deterministic — no model call. Tuned so playwright.dev (entity-in-host) beats a name-collision
    .github.io doc that merely happens to be a doc host."""
    u = (url or "").lower()
    host = _host(u)
    core = _specific_terms(terms)
    sc = 6 * sum(1 for t in core if t in host)         # entity name IN the domain → its OWN site (dominant)
    if _DOC_HOSTS.search(host):
        sc += 3
    if _LOW_AUTHORITY.search(host):
        sc -= 4
    sc += sum(1 for t in core if t in u)               # name anywhere in the url (path)
    if host.endswith(".org") or host.endswith(".dev"):
        sc += 1
    if "stackoverflow.com" in host:
        sc += 2                                          # Q&A: often the exact scattered answer
    return sc


def _is_authoritative(url, terms):
    """Is this page trustworthy enough to OVERRIDE a snippet answer? The entity must actually be in the
    host (its own site), OR it's an official-doc host with the entity in the URL path. Critically this
    REJECTS a name-collision (robotframework's .github.io doc page for a 'playwright' question) — a doc
    host alone is not enough; the page must be about the RIGHT entity."""
    u = (url or "").lower()
    host = _host(u)
    core = _specific_terms(terms)
    in_host = any(t in host for t in core)
    in_url = any(t in u for t in core)
    return in_host or (bool(_DOC_HOSTS.search(host)) and in_url)


def _locate(text, terms, window=1900):
    """IN-PAGE SCENT: a long doc page hides the answer in ONE section; reading text[:1600] misses it (so
    the model confabulates a plausible default). Slide a window over the page and return the segment
    with the densest cluster of the question's key terms — forage to the right spot inside the patch."""
    if not text or len(text) <= window:
        return text or ""
    tl = text.lower()
    core = [t for t in terms if len(t) > 2]
    if not core:
        return text[:window]
    best_off, best_sc, step = 0, -1, 350
    for off in range(0, max(1, len(text) - window) + step, step):
        seg = tl[off:off + window]
        sc = sum(seg.count(t) for t in core) + 3 * sum(1 for t in core if t in seg)
        if sc > best_sc:
            best_sc, best_off = sc, off
    return text[best_off:best_off + window]


def _reformulations(query):
    """Query-rut escape (thesis: on low scent, DIVERSIFY the query). Variants that surface the OFFICIAL
    source when the raw question's top results are blogs/name-collisions. Entity-first + 'documentation'
    reliably pulls up the project's own docs (playwright.dev, requests.readthedocs.io, …)."""
    terms = _entity_terms(query)
    spec = _specific_terms(terms)                      # lead with the DISTINCTIVE entity ('requests', not 'python')
    core = spec or [t for t in terms if len(t) > 2]
    if not core:
        return []
    head, rest = core[0], " ".join([t for t in terms if len(t) > 2][1:6])
    return [f"{head} documentation {rest}", f"{head} official docs {rest}"]


_Q_STOP = {"in", "the", "a", "an", "is", "are", "was", "what", "which", "who", "when", "where", "how",
           "if", "you", "do", "does", "not", "no", "to", "of", "for", "and", "or", "reply", "concisely",
           "with", "just", "name", "list", "that", "this", "it", "its", "by", "on", "at", "from"}


def extract_grounded(query, text):
    """Read a long page and answer ONLY from its text — the user's core demand: really read, don't guess.
    (1) locate the on-topic section; (2) a doc-read prompt that ACCEPTS 'none/no default/unlimited' as a
    real answer (extract_answer wrongly returns NONE for those); (3) anti-confabulation — any number in
    the answer must literally appear on the page, else the model invented it ('60 seconds') → reject."""
    terms = [t for t in _entity_terms(query) if t not in _Q_STOP]
    located = _locate(text, terms, window=1500)
    head = (text or "")[:900]                   # facts often sit in the intro/summary; always include it
    win = head if located[:200] in head else (head + "\n…\n" + located)   # head + the deep on-topic section
    win = win[:2600]
    if not win or len(win) < 30:
        return ""
    out = extract_answer(query, win)            # STRICT first — the proven extractor (keeps the 9 it gets right)
    if not out:
        # FALLBACK only when strict returns nothing: a doc-read prompt that accepts 'none/no default/
        # unlimited' as a real answer (strict extract_answer wrongly rejects "requests do not time out").
        try:
            out = ollama_chat(DOG_MODEL, [
                {"role": "system", "content": "You answer a question using ONLY the provided web-page "
                 "text. State the exact fact it gives. If the page says the value is none / no default / "
                 "unlimited / never / does not apply, say THAT explicitly — it is a valid answer. Do not "
                 "use outside knowledge. If the text genuinely does not address the question, reply NONE."},
                {"role": "user", "content": f"QUESTION: {query}\n\nPAGE TEXT:\n{win}\n\n"
                 "Concise answer, taken only from the text above:"}],
                as_json=False, num_predict=120, timeout=60, temperature=0).strip()
        except Exception:
            return ""
    if not out or out.upper().startswith("NONE"):
        return ""
    wl = win.replace(",", "").lower()
    for n in re.findall(r"\d[\d,\.]*", out):
        if n.replace(",", "").rstrip(".") and n.replace(",", "") not in wl:
            print(f"  grounded: rejected confabulated number {n!r} (not on page)", flush=True)
            _tc("⚠️", f"rejected a guessed number ({n}) — not actually on the page")
            return ""
    # DON'T TRUST THE MODEL: the answer's substance must appear in the actual page text (full text, not
    # just the window) — else it came from training, not the page. (A "none/no default" answer has no
    # salient tokens, so grounded_in returns True and it passes, which is correct.)
    if not grounded_in(out, text):
        _tc("🚫", f"“{out[:28]}” not found in the page — discarding (not answering from memory)")
        return ""
    return out


def verify_page_match(query, url, text):
    """The local LLM judges whether THIS actual page (that we navigated to) is the one the user wants.
    Returns (is_match, reason). This is what stops the dog from asserting a URL it never visited."""
    if not text or len(text) < 40:
        return (False, "the page wouldn't load or was empty")
    try:
        out = ollama_chat(DOG_MODEL, [
            {"role": "system", "content": "You decide whether a web page is the page the user is looking for."},
            {"role": "user", "content": f"USER IS LOOKING FOR: {query}\nPAGE URL: {url}\nPAGE TEXT:\n{text[:1500]}"
             "\n\nIs this very likely the page they want — the RIGHT entity, and its OWN official site (not a "
             "directory, news article, app store, or social profile)? Reply EXACTLY 'MATCH: <short why>' or "
             "'NOMATCH: <short why>'."}],
            as_json=False, num_predict=50, timeout=60, temperature=0).strip()
    except Exception:
        return (False, "couldn't check the page")
    reason = (out.split(":", 1)[1].strip()[:90] if ":" in out else "")
    return (out.upper().startswith("MATCH"), reason)


def find_page(page, sh, query, visited):
    """FIND A PAGE/SITE (not a fact). Search → rank candidates (prefer the entity's OWN domain; skip
    wiki/social/directories) → actually NAVIGATE to each → verify the page CONTENT matches → leave the
    browser ON the best match and PRESENT it ('I found this — is this the page you want?'). Never
    asserts a URL it didn't open. Returns (presentation_string, url)."""
    t0 = time.time()
    steps = []

    def emit(status="running", final=""):
        with sh.lock:
            sh.chain = {"goal": query, "model": DOG_MODEL, "kind": "findpage", "status": status,
                        "plan": [], "hops": steps, "final": final, "elapsed": round(time.time() - t0, 1)}
        write_state(sh, url=(page.url if not page.is_closed() else ""))

    def add(label):
        steps.append({"i": len(steps) + 1, "q": label, "answer": "", "source": "", "favicon": "",
                      "state": "active", "by": "Scout"})
        emit()
        return steps[-1]

    def domain(u):
        try:
            return urllib.parse.urlparse(u).netloc.replace("www.", "") or u[:30]
        except Exception:
            return u[:30]

    # PLATFORM-TARGETED short-circuit: when the goal explicitly names a known platform (a LinkedIn
    # profile, a GitHub repo, a Twitter handle…), the generic "find the official site" flow is WRONG —
    # it penalizes exactly those domains as _NONOFFICIAL and lands elsewhere (a LinkedIn lookup landed
    # on unionplus.org). So detect the platform, search, keep only real in-platform results, and return
    # the top one verbatim (profile paths preferred). The url is real by construction — copied, not composed.
    plat = _named_platform(query)
    if plat:
        host, path_pref = plat
        s = add(f"Find the {host} page 🔍")
        update_pet(page, f"searching {host}… 🐾", None)
        hits = [r for r in web_search(query + f" {host}") if host in _host(r["url"])]
        if path_pref:
            hits.sort(key=lambda r: 0 if path_pref in r["url"].lower() else 1)
        if hits:
            top = hits[0]["url"]
            s.update({"answer": top, "source": top, "favicon": _favicon(top), "state": "done"})
            sit_by_answer(page, domain(top), f"found a {host} page 🐾")
            emit("done", top)
            return top, top
        s.update({"answer": f"no {host} result", "state": "miss"})
        emit("failed")
        return "", ""

    # CONVERSATION STATE: reuse the running find if it's the same hunt (a refinement), else start fresh.
    fs = sh.find if (sh.find and sh.find.get("query") == query) else None
    if not fs:
        fs = {"query": query, "constraints": [], "rejected": [], "last_url": ""}
        with sh.lock:
            sh.find = fs
    constraints, rejected = fs["constraints"], set(fs["rejected"])
    intent = query + (("  [must also match: " + "; ".join(constraints) + "]") if constraints else "")
    search_q = (query + " " + " ".join(constraints)).strip()
    pen_tlds, pref_tlds = _country_adjust(constraints)

    s = add("Search for the site 🔍")
    update_pet(page, f"looking for {query[:30]}… 🐾", None)
    results = web_search(search_q)
    if not results:
        s.update({"answer": "no results", "state": "miss"})
        emit("failed")
        return "", ""
    terms = _entity_terms(query)
    joined = "".join(terms)

    def score(r):
        url, dom = r["url"], domain(r["url"]).lower().replace("-", "")
        sc = -6 if _NONOFFICIAL.search(url) else 0
        if joined and joined[:12] in dom:                 # domain IS the name → happypay.com
            sc += 8
        sc += sum(2 for t in terms if len(t) > 2 and t in dom)
        if any(dom.endswith(p.lstrip(".")) for p in pen_tlds):   # deterministic country signal
            sc -= 7
        if any(("." + dom).endswith(p) for p in pref_tlds):
            sc += 3
        return sc
    ordered = [r for r in sorted(results, key=score, reverse=True) if _norm(r["url"]) not in rejected]
    extra = f" (ruling out {len(rejected)} you said no to)" if rejected else ""
    s.update({"answer": f"{len(ordered)} candidates{extra} — checking the most official-looking", "state": "done"})
    emit()

    # DETERMINISTIC NAME GUARD (membrane lesson): a real match must actually BE the named entity — its
    # name in the domain or on the page — not just "a payments company". Stops forcing globalpayments.com.
    _GENERIC = {"payments", "payment", "company", "companies", "inc", "ltd", "llc", "corp", "official",
                "site", "website", "page", "homepage", "find", "group", "co", "app", "store", "the"}
    core = [t for t in terms if t not in _GENERIC and len(t) > 1]
    core_join = "".join(core)

    def name_evidence(url, text):
        dom = domain(url).lower().replace(".", "").replace("-", "")
        if core_join and core_join[:10] in dom:                 # e.g. happypay in happypaycoza
            return True
        tl = (text or "").lower()
        return bool(core) and all(t in tl for t in core)        # all name tokens present on the page

    best, best_named = None, None
    for r in ordered[:5]:
        c = add(f"Open {domain(r['url'])}")
        c.update({"source": r["url"], "favicon": _favicon(r["url"])})
        update_pet(page, f"opening {domain(r['url'])}… 🐾", None)
        emit()
        try:
            page.goto(r["url"], wait_until="domcontentloaded", timeout=30000)
            visited.add(_norm(r["url"]))
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            stream(page)                               # show each candidate page as it's checked
            text = page.evaluate(BODYTEXT_JS) or ""
        except Exception:
            text = ""
        ok, why = verify_page_match(intent, r["url"], text)     # LLM judgment (against full intent)
        named = name_evidence(r["url"], text)                   # deterministic name check
        confident = ok and named
        c.update({"answer": ("✓ looks like a match" if confident else
                             ("✓ but the name doesn’t match" if ok else "not it")),
                  "state": "done" if confident else "miss"})
        emit()
        if best is None:
            best = r
        if named and best_named is None:
            best_named = (r, why)
        if confident:
            fs["last_url"] = r["url"]
            present = (f"I found this — is this the one?  {r['url']}  ({why}).  "
                       "Say “yes”, or tell me what’s off (e.g. “no, the USA one”).")
            sit_by_answer(page, domain(r["url"]), "is this it? 🐾 — say yes / no")
            emit("done", present)
            return present, r["url"]

    # name matched but the model wasn't fully sure → present it, flagged
    if best_named:
        r, why = best_named
        try:
            page.goto(r["url"], wait_until="domcontentloaded", timeout=30000)
            stream(page)
        except Exception:
            pass
        fs["last_url"] = r["url"]
        present = (f"Closest match by name is  {r['url']}  — is this it? (couldn’t fully confirm).  "
                   "Say “yes” or tell me what’s off.")
        update_pet(page, "is this it? 🐾 (name matches)", None)
        emit("done", present)
        return present, r["url"]

    # nothing matched the NAME — be HONEST rather than forcing a wrong company onto you
    extra = (" matching “" + "; ".join(constraints) + "”") if constraints else ""
    closest = f" Closest match was {domain(best['url'])}, but the name doesn’t line up." if best else ""
    present = (f"I couldn’t confidently find the official page for “{query}”{extra}.{closest} "
               "There may not be one — want me to try a different name or spelling?")
    if best:
        try:
            page.goto(best["url"], wait_until="domcontentloaded", timeout=30000)
            stream(page)
        except Exception:
            pass
        fs["last_url"] = best["url"]
    update_pet(page, "couldn’t confirm a match 🐾", None)
    emit("done", present)
    return present, (best["url"] if best else "")


# ── SOURCE-DIRECTED extraction ──────────────────────────────────────────────────────────────────
# Bake the intelligence into the harness: when the human says WHERE to look ("on this page", and/or
# explicit URLs), don't make the small model orchestrate it — deterministically visit each source in
# turn and extract WHAT they asked for. Handles multi-target requests ("the FAQs here AND on <url>").
_URL_RE = re.compile(r"https?://[^\s)>\"']+", re.I)
_THIS_PAGE_RE = re.compile(r"\b(this|the current|the) (page|site|website|tab)\b|\b(on|right) here\b", re.I)
FULLTEXT_JS = "() => (document.body.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 4000)"


def has_directed_sources(query, current_url):
    if _URL_RE.search(query or ""):
        return True
    return (bool(_THIS_PAGE_RE.search(query or "")) and bool(current_url) and current_url != "about:blank")


def _what_to_find(query):
    q = _URL_RE.sub(" ", query or "")
    m = re.search(r"(?i)\b(?:find|get|fetch|extract|show me|grab|list|pull)\s+"
                  r"(?:the |all |any |another |me |some )*([\w’'\- ]{2,40}?)\s*"
                  r"(?:\bon\b|\bfrom\b|\bin\b|\bat\b|\band\b|$)", q)
    what = (m.group(1).strip() if m else "")
    return what or "the relevant info"


def extract_section(goal, text):
    """Extract a SECTION/LIST (e.g. the FAQs) from page text, not just a one-line fact."""
    if not text or len(text) < 30:
        return ""
    try:
        out = ollama_chat(DOG_MODEL, [
            {"role": "system", "content": "You extract requested content from a web page, faithfully and concisely."},
            {"role": "user", "content": f"From this page, extract: {goal}.\n\nPAGE TEXT:\n{text[:1900]}\n\n"
             "List what you find, briefly (bullet points are fine). If it is genuinely not on this page, "
             "reply exactly NONE."}],
            as_json=False, num_predict=260, timeout=90, temperature=0).strip()
    except Exception:
        return ""
    return "" if (not out or out.upper().startswith("NONE")) else out


# Baked intelligence: if the asked-for section isn't ON the page, it's usually one click away — follow
# a link whose text/href matches it (a "FAQs" link → the FAQ page). Synonyms for common sections.
_SECTION_SYNONYMS = {
    "faq": ["faq", "faqs", "frequently asked", "help", "support"],
    "contact": ["contact", "contact us", "support"],
    "about": ["about", "about us", "company"],
    "pricing": ["pricing", "plans", "price"],
    "careers": ["careers", "jobs", "join"],
    "terms": ["terms", "terms of service", "terms and conditions"],
    "privacy": ["privacy", "privacy policy"],
}


def _section_keywords(what):
    w = (what or "").lower().strip()
    for k, v in _SECTION_SYNONYMS.items():
        if k in w:
            return v
    return [t for t in re.findall(r"[a-z]{3,}", w)] or [w]


FIND_LINK_JS = r"""
(kws) => {
  const norm = s => (s||'').toLowerCase().replace(/\s+/g,' ').trim();
  const as = [...document.querySelectorAll('a[href]')].filter(a => a.href && !a.href.startsWith('javascript'));
  for (const a of as) { const t = norm(a.innerText);
    if (kws.some(k => t === k || t === k + 's')) return a.href; }          // exact nav match first
  for (const a of as) { const t = norm(a.innerText), h = (a.href||'').toLowerCase();
    if (kws.some(k => t.includes(k) || h.includes('/' + k))) return a.href; }
  return '';
}
"""


def find_directed(page, sh, query, visited):
    """The per-source loop. Go to each named source (this page + explicit URLs) and extract WHAT was
    asked. Returns (combined_text, last_url), or (None, '') if no explicit sources were named."""
    t0 = time.time()
    steps = []

    def emit(status="running", final=""):
        for i, s in enumerate(steps):
            lo = s.get("_mark", 0)
            hi = steps[i + 1].get("_mark", len(_TRACE)) if i + 1 < len(steps) else len(_TRACE)
            s["trace"] = list(_TRACE[lo:hi])
        with sh.lock:
            sh.chain = {"goal": query, "model": DOG_MODEL, "kind": "directed", "status": status,
                        "plan": [], "hops": steps, "final": final,
                        "trace": list(_TRACE), "elapsed": round(time.time() - t0, 1)}
        write_state(sh, url=(page.url if not page.is_closed() else ""))

    def add(label):
        steps.append({"i": len(steps) + 1, "q": label, "answer": "", "source": "", "favicon": "",
                      "state": "active", "by": "Scout", "_mark": len(_TRACE), "trace": []})
        emit()
        return steps[-1]

    def domain(u):
        try:
            return urllib.parse.urlparse(u).netloc.replace("www.", "") or u[:30]
        except Exception:
            return u[:30]

    what = _what_to_find(query)
    cur = page.url if not page.is_closed() else ""
    targets = []
    if _THIS_PAGE_RE.search(query) and cur and cur != "about:blank":
        targets.append(("this page", cur, True))
    for u in _URL_RE.findall(query):
        targets.append((domain(u), u.rstrip(".,)'\""), False))
    if not targets:
        return None, ""

    kws = _section_keywords(what)
    is_section = any(k in (what or "").lower() for k in _SECTION_SYNONYMS)

    def load_and_read(target_url, do_goto):
        if do_goto:
            page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
            visited.add(_norm(target_url))
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
        page.wait_for_timeout(900)                    # let JS paint (accordions, SPA content)
        stream(page)                                  # show the directed page live
        t = page.evaluate(FULLTEXT_JS) or ""
        if len(t) < 200:                              # thin / lazy-loaded → scroll + retry once
            try:
                page.mouse.wheel(0, 2200)
                page.wait_for_timeout(900)
                t = page.evaluate(FULLTEXT_JS) or t
            except Exception:
                pass
        return t

    def gstatus(req_url):
        """Classify the CURRENTLY loaded page (after redirects) as open/gated/blocked."""
        cur_url = page.url if not page.is_closed() else req_url
        try:
            pw = page.evaluate(PWFIELDS_JS) or 0
        except Exception:
            pw = 0
        try:
            txt = page.evaluate(FULLTEXT_JS) or ""
        except Exception:
            txt = ""
        return gate_status(req_url, cur_url, txt, pw)

    results, gated = [], []
    for label, url, is_current in targets:
        c = add(f"{'This page' if is_current else 'Open'}: {label}")
        c.update({"source": url, "favicon": _favicon(url)})
        update_pet(page, f"reading {label} for {what[:24]}… 🐾", None)
        emit()
        try:
            text = load_and_read(url, not is_current)
        except Exception:
            text = ""
        cur_url = page.url if not page.is_closed() else url
        _tc("📖", f"opened {label}")
        status = gstatus(url)                            # GATE CHECK — is this a login/signup/paywall?
        if status in ("gated", "blocked"):
            _tc("🔒", f"{label} is {status} (login/paywall) — staying out, not logging in")
        # BAKED INTELLIGENCE — PREFER THE DEDICATED SECTION PAGE (skip when gated: don't fish in a login form).
        on_it = is_section and any(k in (cur_url or "").lower() for k in kws)
        if is_section and not on_it and status == "open":
            try:
                link = page.evaluate(FIND_LINK_JS, kws)
            except Exception:
                link = ""
            if link and _norm(link) != _norm(cur_url):
                c["q"] = f"{c['q']} → opening the “{what}” page"
                c.update({"source": link, "favicon": _favicon(link)})
                emit()
                try:
                    text = load_and_read(link, True) or text
                    url = link
                    status = gstatus(link)               # following the link may bounce us to the gate too
                except Exception:
                    pass
        # On a gate, DON'T mine the login form for a fake answer — the main content is closed. (A login
        # page's chrome confuses the extractor into returning the form text as if it were content.)
        got = extract_section(what, text) if status == "open" else ""
        print(f"  gate: {label} status={status} got={bool(got)}", flush=True)
        if not got and status in ("gated", "blocked"):
            gated.append((label, status))
            c.update({"answer": f"🔒 {status} — staying out", "state": "miss"})
        else:
            c.update({"answer": (got[:70] if got else "couldn’t find it here"),
                      "state": "done" if got else "miss"})
        emit()
        results.append((label, url, got))

    found = [(lab, url, got) for lab, url, got in results if got]
    # GATED OUTCOME: nothing public answered AND at least one target was a wall → report the gate honestly,
    # don't dump login-form chrome and don't fabricate. (Stay at the gate, tell the user.)
    if not found and gated:
        lab, status = gated[0]
        rep = gate_report(lab, what, status)
        emit("done", rep)
        return rep, (targets[-1][1] if targets else "")

    parts = [f"📄 {lab} ({url}):\n{got or '— not found on this page —'}" for lab, url, got in results]
    final = f"Here’s the {what} I found:\n\n" + "\n\n".join(parts)
    emit("done", final)
    return final, (targets[-1][1] if targets else "")


# ---- shared state between the dog (main thread) and the subconscious (bg thread) ----
class Shared:
    def __init__(self, goal):
        self.lock = threading.Lock()
        self.goal = goal
        self.snapshot = None          # latest {url, text, recent} the dog wrote; the mind reads this
        self.guidance = ""            # pending nudge for the dog (from subconscious or human)
        self.last_thought = ""        # most recent subconscious thought (for the dashboard)
        self.dog_action = ""
        self.step = 0
        self.status = "running"
        self.finding = ""
        self.stop = False
        self.done = False
        self.chain = None             # GLASS BRAIN: live decompose-chain the /brain board renders (the
                                      #   Pack's Skeptic verdict rides inside it as chain["skeptic"])
        self.giant = None             # RACE THE GIANT: a bigger model answering from frozen memory
        self.find = None              # TALK: live page-find conversation state (query, constraints, rejected)


# ---- the on-page view (number useful elements; show real content, not chrome) ----
ANNOTATE_JS = r"""
() => {
  document.querySelectorAll('[data-tama-idx]').forEach(e => e.removeAttribute('data-tama-idx'));
  const sel = 'a,button,input,textarea,select,[role=button],[role=link],[contenteditable=true]';
  const cands = [];
  for (const e of document.querySelectorAll(sel)) {
    const r = e.getBoundingClientRect();
    if (r.width < 3 || r.height < 3) continue;
    const vh = window.innerHeight || 800;
    if (r.bottom < -300 || r.top > vh * 3) continue;
    const st = window.getComputedStyle(e);
    if (st.visibility === 'hidden' || st.display === 'none') continue;
    const tag = e.tagName.toLowerCase();
    const typ = (e.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && typ === 'hidden') continue;
    const clickyInput = ['submit','button','image','reset','checkbox','radio','file'].includes(typ);
    const isInput = (tag === 'textarea') || e.getAttribute('contenteditable') === 'true' ||
                    (tag === 'input' && !clickyInput);
    let label = (e.placeholder || e.getAttribute('aria-label') || e.getAttribute('name') ||
                 e.innerText || e.value || e.title || '').trim().replace(/\s+/g, ' ').slice(0, 90);
    if (isInput && !label) label = '(' + (typ || 'text') + ' field)';
    let score = 0;
    if (isInput) score += 1000;
    score += Math.min(label.length, 70);
    if (tag === 'a' && label.length > 8) score += 25;
    cands.push({ e, tag, label, score, isInput });
  }
  cands.sort((a, b) => b.score - a.score);
  return cands.slice(0, 25).map((c, i) => {
    c.e.setAttribute('data-tama-idx', i);
    return { i, tag: c.tag, label: c.label, input: c.isInput,
             href: (c.tag === 'a' && c.e.href) ? c.e.href : '' };
  });
}
"""

HIGHLIGHT_JS = """
(idx) => { const e = document.querySelector('[data-tama-idx="' + idx + '"]');
  if (e) { e.style.outline='3px solid #ff3b30'; e.style.outlineOffset='2px';
           e.scrollIntoView({block:'center', behavior:'instant'}); } }
"""

BODYTEXT_JS = r"""
() => {
  const strip = (root) => { const c = root.cloneNode(true);
    c.querySelectorAll('script,style,noscript,svg').forEach(n => n.remove());
    return (c.innerText || '').replace(/\s+/g, ' ').trim(); };
  // A page's own one-line summary lives in its meta description / og:description (e.g. a GitHub
  // repo's tagline, a product's pitch) — content the <p> scrape misses. Lead with it; it's often
  // the exact answer for "what does this site/repo say it does".
  const meta = (s) => { const e = document.querySelector(s); return e ? (e.content || '').trim() : ''; };
  const summary = (meta('meta[name="description"]') || meta('meta[property="og:description"]')).trim();
  const pre = summary ? summary + ' — ' : '';
  // prefer real content paragraphs (article intro, search results) over page chrome/nav
  const ps = [...document.querySelectorAll(
      '#mw-content-text .mw-parser-output > p, main p, article p, .result__snippet, [data-testid="result"]')]
    .map(p => (p.innerText || '').trim()).filter(t => t.length > 40);
  if (ps.length) return (pre + ps.join(' ')).replace(/\s+/g, ' ').slice(0, 1100);
  const main = document.querySelector('main,[role=main],#links,article,[data-testid="mainline"],#mw-content-text');
  let t = main ? strip(main) : '';
  if (t.length < 40) t = strip(document.body);
  return (pre + t).slice(0, 1100);
}
"""

# FULL page text for DEEP READING (the deepen pass). BODYTEXT_JS caps at 1100 chars for snippet-style
# 'find one fact in an article'; a scattered-web answer often lives PAST char 1100 in a long doc, so the
# deepen needs the whole main-content innerText (chrome stripped), capped high enough for _locate to
# forage to the right section.
FULLTEXT_JS = r"""
() => {
  const strip = (root) => { const c = root.cloneNode(true);
    c.querySelectorAll('script,style,noscript,svg,nav,header,footer,aside').forEach(n => n.remove());
    return (c.innerText || '').replace(/\s+/g, ' ').trim(); };
  const main = document.querySelector(
    'main,[role=main],article,#mw-content-text,.md-content,.document,#main-content,.markdown-body,.content');
  let t = main ? strip(main) : '';
  if (t.length < 200) t = strip(document.body);
  return t.slice(0, 14000);
}
"""


# ---- the on-screen PET: a little creature injected into the page that walks to what it's doing
#      and shows its thoughts in a speech bubble. Re-injected on every navigation via add_init_script. ----
PET_INIT_BODY = r"""
(() => {
  if (window.__tamaPet) return;
  window.__tamaPet = true;
  window.__tamaPendingAction = null;     // pet pills set this; the agent polls + clears it
  const PILLS = [['🪑 sit','sit'], ['🛑 stop','stop'], ['💬 talk','talk']];
  let pillsOpen = false;
  const make = () => {
    if (document.getElementById('tama-pet') || !document.body) return;
    const w = document.createElement('div');
    w.id = 'tama-pet';
    w.style.cssText = 'position:fixed;z-index:2147483647;left:24px;top:130px;pointer-events:auto;' +
      'transition:left .6s cubic-bezier(.34,1.56,.64,1),top .6s cubic-bezier(.34,1.56,.64,1);font-family:ui-sans-serif,system-ui;';
    w.innerHTML =
      '<div id="tama-bubble" style="position:absolute;bottom:60px;left:50%;transform:translateX(-50%);' +
      'background:#fff;color:#10151c;border:2px solid #58a6ff;border-radius:14px;padding:6px 10px;' +
      'font-size:13px;line-height:1.3;max-width:260px;width:max-content;box-shadow:0 8px 22px rgba(0,0,0,.28);display:none;"></div>' +
      '<div id="tama-pills" style="position:absolute;bottom:56px;left:50%;transform:translateX(-50%);display:none;gap:6px;"></div>' +
      '<div id="tama-sprite" title="click me 🐾" style="font-size:48px;cursor:pointer;' +
      'filter:drop-shadow(0 3px 6px rgba(0,0,0,.45));animation:tamaBob 1.6s ease-in-out infinite;">🐕</div>';
    const st = document.createElement('style');
    st.textContent = '@keyframes tamaBob{0%,100%{transform:translateY(0)}50%{transform:translateY(-7px)}}';
    document.documentElement.appendChild(st);
    document.documentElement.appendChild(w);
    const sprite = w.querySelector('#tama-sprite'), pills = w.querySelector('#tama-pills'), bubble = w.querySelector('#tama-bubble');
    const say = (t) => { bubble.textContent = t; bubble.style.display = 'block'; };
    const renderPills = () => {
      pills.innerHTML = PILLS.map(p => '<span data-k="' + p[1] + '" style="background:#161b22;border:1px solid #58a6ff;' +
        'color:#e6edf3;border-radius:999px;padding:5px 10px;font-size:12px;cursor:pointer;white-space:nowrap;' +
        'box-shadow:0 4px 12px rgba(0,0,0,.4);">' + p[0] + '</span>').join('');
      pills.querySelectorAll('span').forEach(el => el.onclick = (e) => {
        e.stopPropagation(); const k = el.dataset.k;
        if (k === 'talk') { const t = window.prompt('Talk to your dog 🐕 — tell me what to fetch, say "yes" if a page is right, or "no, ..." to refine:');
          if (t && t.trim()) { window.__tamaPendingAction = {kind:'talk', text:t.trim()}; say('listening 👂'); } }
        else { window.__tamaPendingAction = {kind:k}; say(k === 'sit' ? 'sitting 🪑' : 'stopping 🛑'); }
        pills.style.display = 'none'; pillsOpen = false;
      });
    };
    sprite.onmouseenter = () => { if (!pillsOpen) { sprite.style.transform = 'scale(1.12) rotate(-6deg)'; say("👀 what's my master up to?"); } };
    sprite.onmouseleave = () => { if (!pillsOpen) { sprite.style.transform = ''; setTimeout(() => { if (!pillsOpen) bubble.style.display = 'none'; }, 1400); } };
    sprite.onclick = (e) => { e.stopPropagation(); pillsOpen = !pillsOpen;
      if (pillsOpen) { renderPills(); pills.style.display = 'flex'; bubble.style.display = 'none'; } else { pills.style.display = 'none'; } };
    document.addEventListener('click', (e) => {
      pillsOpen = false; pills.style.display = 'none';
      if (w.contains(e.target)) return;                 // clicking the pet itself → its own handlers
      const W = window.innerWidth || 1200, H = window.innerHeight || 800;
      const x = Math.min(W - 60, Math.max(8, e.clientX - 24));   // walk to where the master clicked
      const y = Math.min(H - 60, Math.max(70, e.clientY - 24));
      window.__tamaSet(undefined, 'coming! 🐾', x, y);
    });
  };
  window.__tamaSet = (emoji, sayTxt, x, y) => {
    make();
    const w = document.getElementById('tama-pet'); if (!w) return;
    if (typeof x === 'number' && typeof y === 'number') { w.style.left = Math.max(8, x) + 'px'; w.style.top = Math.max(70, y) + 'px'; }
    const s = document.getElementById('tama-sprite'); if (s && emoji) s.textContent = emoji;
    const b = document.getElementById('tama-bubble'), p = document.getElementById('tama-pills');
    const open = p && p.style.display !== 'none';     // don't stomp the pills/awareness UI
    if (b && !open) { if (sayTxt) { b.textContent = sayTxt; b.style.display = 'block'; } else { b.style.display = 'none'; } }
  };
  if (document.body) make(); else document.addEventListener('DOMContentLoaded', make);
})();
"""

PET_SET_JS = r"""
([emoji, say, idx]) => {
  if (!window.__tamaSet) return;
  const W = window.innerWidth || 1200, H = window.innerHeight || 800;
  let x = W / 2 - 30, y = H / 2 - 30;            // DEFAULT: center of the screen (never the edge)
  if (idx !== null && idx !== undefined) {
    const e = document.querySelector('[data-tama-idx="' + idx + '"]');
    if (e) { const r = e.getBoundingClientRect();
             x = Math.min(W - 70, r.right + 12); y = Math.max(70, r.top + r.height / 2); }
  }
  window.__tamaSet(emoji, say, x, y);
}
"""

# highlight the answer text ON the page and return where to sit the pet next to it
HIGHLIGHT_TEXT_JS = r"""
(needle) => {
  const old = document.getElementById('tama-hl');
  if (old) old.replaceWith(document.createTextNode(old.textContent));   // clear previous highlight
  if (!needle) return null;
  needle = needle.trim();
  const tries = [needle];
  const words = needle.split(/\s+/).filter(w => w.length > 3).sort((a, b) => b.length - a.length);
  if (words[0]) tries.push(words[0]);                                   // fallback: the longest word
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentElement &&
      !['SCRIPT','STYLE','MARK','NOSCRIPT'].includes(n.parentElement.tagName) &&
      n.nodeValue.trim()) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
  for (const t of tries) {
    const tl = t.toLowerCase(); let node;
    walker.currentNode = document.body;
    while (node = walker.nextNode()) {
      const i = node.nodeValue.toLowerCase().indexOf(tl);
      if (i < 0) continue;
      try {
        const range = document.createRange();
        range.setStart(node, i); range.setEnd(node, i + t.length);
        const mark = document.createElement('mark');
        mark.id = 'tama-hl';
        mark.style.cssText = 'background:#ffe14d;color:#10151c;border-radius:3px;padding:0 2px;box-shadow:0 0 0 4px #ffe14d;';
        range.surroundContents(mark);
        mark.scrollIntoView({block: 'center', behavior: 'instant'});
        const r = mark.getBoundingClientRect();
        return { x: Math.min((window.innerWidth||1200) - 64, r.right + 10), y: Math.max(70, r.top - 6) };
      } catch (e) { /* range spanned elements — try next match */ }
    }
  }
  return null;
}
"""


def update_pet(page, say, idx=None):
    try:
        page.evaluate(PET_SET_JS, [PET_EMOJI, (say or "")[:180], idx])
    except Exception:
        pass


def update_pet_say(page, say):
    """Change the pet's bubble WITHOUT moving it (null coords → __tamaSet leaves position alone)."""
    try:
        page.evaluate("([e, s]) => window.__tamaSet && window.__tamaSet(e, s, null, null)",
                      [PET_EMOJI, (say or "")[:180]])
    except Exception:
        pass


def sit_by_answer(page, answer, say):
    """Highlight the answer text on the page and sit the pet right next to it. Falls back to center."""
    pos = None
    try:
        pos = page.evaluate(HIGHLIGHT_TEXT_JS, (answer or "")[:120])
    except Exception:
        pos = None
    if pos and isinstance(pos, dict):
        try:
            page.evaluate("([e, s, x, y]) => window.__tamaSet && window.__tamaSet(e, s, x, y)",
                          [PET_EMOJI, (say or "")[:180], pos["x"], pos["y"]])
            return
        except Exception:
            pass
    update_pet(page, say, None)   # center if we couldn't find the text


def do_save(act, fallback_text):
    name = re.sub(r"[^\w.\- ]", "", act.get("filename", "tama_note.txt")).strip() or "tama_note.txt"
    if "." not in name:
        name += ".txt"
    text = (act.get("text") or "").strip() or fallback_text
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, os.path.basename(name))
    with open(path, "w") as f:
        f.write(text)
    return path


def save_target(goal):
    """If the goal asks to save to a file, return the filename, else None. This lets save-tasks
    finish deterministically: once we've auto-extracted the answer, we write the file OURSELVES —
    otherwise auto-finish would end the mission before the small model ever issues a `save`."""
    g = (goal or "").lower()
    if not re.search(r"\bsave\b|\bwrite\b|\.txt\b|\.md\b|\.csv\b", g):
        return None
    m = re.search(r"(?:named|called|file)\s+['\"]?([\w.\-]+\.(?:txt|md|csv|json))", g)
    if not m:
        m = re.search(r"([\w.\-]+\.(?:txt|md|csv|json))", goal or "")
    return m.group(1) if m else "tama_note.txt"


def maybe_save(goal, answer):
    """If `goal` is a save-task, write `answer` to the requested file. Returns an augmented status
    string (or the answer unchanged). Safe no-op for non-save goals."""
    fname = save_target(goal)
    if not fname:
        return answer
    try:
        path = do_save({"filename": fname, "text": answer}, answer)
        return f"{answer} (saved to {os.path.basename(path)})"
    except Exception:
        return answer


def _norm(url):
    """Normalize a URL for 'have I been here' comparison: drop #fragment + trailing slash."""
    u = (url or "").split("#")[0].strip()
    return u[:-1] if u.endswith("/") else u


def observe(page, visited=None):
    try:
        els = page.evaluate(ANNOTATE_JS)
    except Exception:
        els = []
    vset = visited or set()
    lines = []
    for e in els:
        if not (e.get("label") or e.get("input")):
            continue
        tag = "INPUT" if e.get("input") else e["tag"]
        explored = e.get("href") and _norm(e["href"]) in vset
        lines.append(f"[{e['i']}] {tag}: {e['label']}" + ("  (already explored — skip)" if explored else ""))
    try:
        text = page.evaluate(BODYTEXT_JS) or ""
    except Exception:
        text = ""
    seen = ""
    if vset:
        seen = "\n\nPAGES YOU ALREADY EXPLORED THIS RUN (do NOT go back to these — they had nothing):\n" + \
               "\n".join(f"- {u}" for u in list(vset)[-10:])
    view = (f"URL: {page.url}\nPAGE TEXT (excerpt): {text}\n\nELEMENTS YOU CAN USE:\n" +
            ("\n".join(lines) if lines else "(none — try scroll or goto)") + seen)
    return view, text, els


def write_state(sh, **extra):
    os.makedirs(BDIR, exist_ok=True)
    with sh.lock:
        data = {"status": sh.status, "task": sh.goal, "step": sh.step, "url": extra.get("url", ""),
                "dog_action": sh.dog_action, "subconscious": sh.last_thought, "finding": sh.finding,
                "chain": sh.chain, "giant": sh.giant, "mind_on": MIND_ON, "ts": time.time()}
    data.update({k: v for k, v in extra.items() if k != "url" or v})
    tmp = STATE_F + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, STATE_F)


def read_human_nudge():
    """A nudge the human dropped from the dashboard. Returns (guidance, stop, pause)."""
    try:
        if os.path.exists(REPLY_F):
            with open(REPLY_F) as f:
                d = json.load(f)
            os.remove(REPLY_F)
            dec = d.get("decision", "")
            return (d.get("guidance", "").strip(), dec == "stop", dec == "pause")
    except Exception:
        pass
    return "", False, False


def read_page_action(page):
    """Poll the pet pills the human clicked INSIDE the Chromium window. Returns (guidance, stop, pause)."""
    try:
        a = page.evaluate("() => { const x = window.__tamaPendingAction; window.__tamaPendingAction = null; return x; }")
    except Exception:
        a = None
    if not a:
        return ("", False, False)
    k = a.get("kind")
    if k == "stop":
        return ("", True, False)
    if k == "sit":
        return ("", False, True)
    if k == "talk":
        return ((a.get("text") or "").strip(), False, False)   # the human is talking to the dog
    return ("", False, False)


def snap_shot(page):
    # NOTE: Playwright infers the image format from the path extension — the temp file MUST end in
    # .png (a .tmp suffix silently errors), so we write to _shot_tmp.png then atomically swap.
    try:
        tmp = os.path.join(BDIR, "_shot_tmp.png")
        page.screenshot(path=tmp, full_page=False, timeout=5000)
        os.replace(tmp, SHOT_F)
    except Exception as e:
        print(f"  screenshot failed: {e}", flush=True)


def stream(page):
    """Refresh the LIVE view — screenshot + board state — so /brain's screen tracks each action in real
    time instead of lagging the reasoning. No-op unless this is a watchable run (TAMA_SHOW=1)."""
    if not SHOW or _LIVE_SH is None or page is None:
        return
    try:
        if not page.is_closed():
            snap_shot(page)
            write_state(_LIVE_SH, url=page.url)
    except Exception:
        pass


# ---- the subconscious: a separate thread that reasons and posts course-corrections ----
def subconscious_loop(sh):
    while True:
        with sh.lock:
            if sh.stop:
                return
            snap = sh.snapshot
            idle = sh.status != "running"
        if not snap or idle:        # rest while the dog rests
            time.sleep(2)
            continue
        prompt = (f"GOAL: {sh.goal}\n\nThe dog is here right now:\n"
                  f"- URL: {snap.get('url','')}\n"
                  f"- Its recent actions: {snap.get('recent','(none yet)')}\n"
                  f"- What the page shows: {snap.get('text','')[:600]}\n\n"
                  "Think it through, then end with the GUIDANCE: line.")
        try:
            out = ollama_chat(MIND_MODEL, [{"role": "system", "content": MIND_SYSTEM},
                                           {"role": "user", "content": prompt}],
                              as_json=False, num_predict=320, timeout=120)
        except Exception:
            time.sleep(3)
            continue
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL)   # drop deepseek's scratchpad
        m = re.search(r"GUIDANCE:\s*(.+)", out, flags=re.IGNORECASE)
        directive = (m.group(1).strip() if m else "").strip().strip('"')
        if directive and directive.lower() not in ("continue", "keep going", "none", ""):
            with sh.lock:
                sh.guidance = directive
                sh.last_thought = directive
            write_state(sh)
        # COOLDOWN: deepseek is heavy — back-to-back thinking starves the dog on a 16GB Mac and makes
        # it crawl. Rest between reflections so the dog stays fast; the mind still chimes in periodically.
        cooldown = int(os.environ.get("TAMA_BROWSER_MIND_COOLDOWN", "18"))
        for _ in range(cooldown):
            with sh.lock:
                if sh.stop:
                    return
            time.sleep(1)


def dog_decide(goal, view, guidance, history):
    msgs = [{"role": "system", "content": DOG_SYSTEM}, {"role": "user", "content": f"GOAL: {goal}"}]
    for h in history[-4:]:
        msgs.append({"role": "assistant", "content": h})
    user = view
    if guidance:
        user = f"🧠 YOUR SUBCONSCIOUS SAYS: {guidance}\n(Follow this instinct.)\n\n" + view
    msgs.append({"role": "user", "content": user})
    try:
        content = ollama_chat(DOG_MODEL, msgs, as_json=True, num_predict=200, timeout=90)
        return json.loads(content)
    except ValueError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        return json.loads(m.group(0)) if m else {"action": "scroll"}
    except Exception:
        return {"action": "scroll"}


def friendly(act):
    a = (act.get("action") or "").lower()
    return {"goto": "sniffing out a page… 🐾", "scroll": "scrolling for more…",
            "click": "clicking that…", "type": f"typing “{act.get('text','')[:24]}”…",
            "save": "saving it for you… 🦴", "done": "fetched it! 🦴"}.get(a, "thinking…")


def run_mission(page, sh, goal, max_steps, visited):
    """One fetch. Drives the dog until it's done or out of steps. Never closes the browser (the
    session lives between missions). `visited` is the set of pages explored THIS run — the dog avoids
    going back to them (so it stops checking a dead path twice). Detects pause/stop/window-close."""
    history, last_sig, waste = [], "", 0
    answer, last_text, completed = "", "", False
    step = 0
    _TRACE.clear()                                   # fresh tool-call trace for this mission
    _tc("🎯", f"new case: {goal[:80]}")

    # TALK — if the dog just presented a page and the human is replying to "is this it?":
    #   yes    → lock it in (the human's confirmation is the terminal signal).
    #   refine → fold the feedback in as a new CONSTRAINT, reject the shown page, and re-find.
    #   new    → drop the conversation and treat it as a fresh request.
    if sh.find and not page.is_closed():
        verdict = classify_reply(goal)
        if verdict == "yes":
            url = sh.find.get("last_url") or page.url
            with sh.lock:
                sh.chain = {"goal": sh.find["query"], "model": DOG_MODEL, "kind": "findpage",
                            "status": "confirmed", "plan": [], "hops": [], "final": f"✅ Locked in: {url}",
                            "elapsed": 0.0}
            update_pet_say(page, "🦴 that’s the one! locked in")
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            sh.find = None
            return {"completed": True, "answer": f"🦴 Locked in: {url}", "steps": 1, "text": url}
        if verdict == "refine":
            sh.find["constraints"].append(goal)
            if sh.find.get("last_url"):
                sh.find["rejected"].append(_norm(sh.find["last_url"]))
            goal = sh.find["query"]          # re-run the SAME hunt with the new constraint (find_page reads sh.find)
        else:
            sh.find = None                   # a brand-new request

    # GLASS BRAIN: seed a single-card board (the "case file") immediately. If the question turns out to
    # be multi-hop, solve_chain replaces this with the live multi-card chain; otherwise run() finalizes
    # it with the dog's answer when the mission ends.
    with sh.lock:
        sh.chain = {"goal": goal, "model": DOG_MODEL, "kind": "single", "status": "running",
                    "plan": [], "hops": [], "final": "", "elapsed": 0.0}

    # RACE THE GIANT: the bigger model answers FIRST, from memory (no internet) — then the pet browses
    # to check it. Run it SEQUENTIALLY (not concurrently): two Ollama models at once just queue and
    # starve the little pet on a 16 GB Mac. Narratively better too — the giant guesses, the pet verifies.
    if os.environ.get("TAMA_RACE", "0") == "1" and not page.is_closed():
        race_giant(sh, goal)

    # SOURCE-DIRECTED FIRST: the human named WHERE to look ("on this page" and/or explicit URLs) — go to
    # each source and extract what they asked. Handles multi-target ("the FAQs here AND on <url>").
    if has_directed_sources(goal, page.url if not page.is_closed() else "") and not page.is_closed():
        with sh.lock:
            sh.dog_action = "going to the pages you named… 🐾"
        try:
            out, _u = find_directed(page, sh, goal, visited)
        except Exception as e:
            print(f"  find_directed failed: {e}", flush=True)
            out = None
        if out:
            with sh.lock:
                sh.dog_action = json.dumps({"action": "present", "answer": out[:120]})[:160]
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            return {"completed": True, "answer": out, "steps": 1, "text": out}

    # FIND A PAGE/SITE FIRST: "find the official page for X" is not a fact lookup — navigate to a real
    # candidate, verify its CONTENT, and PRESENT it for confirmation (never assert an unvisited URL).
    if looks_like_find_page(goal) and not page.is_closed():
        with sh.lock:
            sh.dog_action = "finding the right page… 🐾"
        try:
            present, _purl = find_page(page, sh, goal, visited)
        except Exception as e:
            print(f"  find_page failed: {e}", flush=True)
            present = ""
        if present:
            with sh.lock:
                sh.dog_action = json.dumps({"action": "present", "answer": present})[:160]
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            return {"completed": True, "answer": present, "steps": 1, "text": present}

    # MULTI-HOP FIRST: if the question chains facts ("capital of the country that won…"), decompose and
    # forage each hop deterministically. Succeeds → finish; fails/single-hop → fall through to the dog.
    if looks_multihop(goal) and not page.is_closed():
        with sh.lock:
            sh.dog_action = "thinking through the steps… 🧠"
        update_pet(page, "breaking this into steps… 🧠", None)
        try:
            chained = solve_chain(page, sh, goal, visited)
        except Exception as e:
            print(f"  multi-hop failed: {e}", flush=True)
            chained = None
        if chained:
            answer = maybe_save(goal, chained)
            try:
                last_text = page.evaluate(BODYTEXT_JS) or ""
            except Exception:
                last_text = ""
            sit_by_answer(page, chained, f"chained it! 🦴 {chained[:60]}")
            with sh.lock:
                sh.dog_action = json.dumps({"action": "done", "answer": answer})[:160]
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            return {"completed": True, "answer": answer, "steps": 1, "text": last_text}

    # DOG FINDS STUFF: the deterministic finder (this page → search → result-by-result → wiki). This is
    # the heart of "a dog that finds stuff". Falls through to the free-roam ReAct loop only if it whiffs.
    if not page.is_closed():
        try:
            found, fsrc = find_info(page, sh, goal, visited)
        except Exception as e:
            print(f"  find failed: {e}", flush=True)
            found = ""
        if found:
            answer = maybe_save(goal, found)
            with sh.lock:
                sh.dog_action = json.dumps({"action": "done", "answer": answer})[:160]
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            return {"completed": True, "answer": answer, "steps": 1, "text": found}

    for step in range(1, max_steps + 1):
        if page.is_closed():
            return {"closed": True, "completed": completed, "answer": answer, "steps": step, "text": last_text}
        sh.step = step
        page.wait_for_timeout(500)
        visited.add(_norm(page.url))                 # remember where we are so we don't loop back
        view, last_text, els = observe(page, visited)
        input_idx = {str(e["i"]) for e in els if e.get("input")}
        with sh.lock:
            sh.snapshot = {"url": page.url, "text": last_text, "recent": " | ".join(history[-4:])}
            guidance = sh.guidance
            sh.guidance = ""
        human_g, human_stop, human_pause = read_human_nudge()
        pg_g, pg_stop, pg_pause = read_page_action(page)     # pet pills clicked inside the browser
        if human_stop or pg_stop:
            return {"stop": True, "completed": completed, "answer": answer, "steps": step, "text": last_text}
        if human_pause or pg_pause:
            return {"pause": True, "completed": completed, "answer": answer, "steps": step, "text": last_text}
        guidance = " ".join(g for g in (guidance, human_g, pg_g) if g).strip()

        # ── DETERMINISTIC AUTO-FINISH ────────────────────────────────────────────────────────
        # The small model lands on the answer page but won't say "done" — it loops typing the answer
        # into the page. So we read the page OURSELVES every step: if it answers the goal, finish.
        # Gate: step≥2 (skip the blank start page), real content (not a SERP/listing). A Wikipedia
        # dead-end page → steer the dog to SEARCH instead of guessing more bad URLs.
        if step >= 2 and len(last_text) >= 80 and not is_listing(page.url):
            if is_dead_page(last_text):
                guidance = (guidance + ' that page does not exist — use '
                            '{"action":"search","query":"..."} instead of guessing URLs.').strip()
            else:
                got = extract_answer(goal, last_text)
                if got:
                    answer, completed = maybe_save(goal, got), True
                    sh.dog_action = json.dumps({"action": "done", "answer": answer})[:160]
                    sit_by_answer(page, got, f"found it! 🦴 {got[:60]}")
                    write_state(sh, url=page.url)
                    print(f"step {step}: AUTO-FINISH {answer[:80]}", flush=True)
                    break

        act = dog_decide(goal, view, guidance, history)
        a = (act.get("action") or "").lower()
        idx = act.get("index")
        sh.dog_action = json.dumps(act)[:160]
        update_pet(page, guidance or friendly(act), idx if a in ("type", "click") else None)
        snap_shot(page)
        write_state(sh, url=page.url)
        print(f"step {step}: {sh.dog_action}" + (f"  [mind: {guidance[:60]}]" if guidance else ""), flush=True)

        sig = json.dumps([a, idx, act.get("text", ""), act.get("url", "")])
        if a == "type" and not str(act.get("text", "")).strip():
            history.append(json.dumps(act)); waste += 1; continue
        if a == "type" and input_idx and str(idx) not in input_idx:
            # the dog aimed text at a non-typeable element — point it at a real field instead of erroring
            with sh.lock:
                sh.guidance = f"index {idx} is NOT a text field. Type only into an INPUT element: {sorted(input_idx)}"
            history.append(json.dumps(act)); waste += 1; continue
        if sig == last_sig and a != "done":
            history.append(json.dumps(act)); waste += 1
            with sh.lock:
                sh.guidance = sh.guidance or "you are repeating yourself and stuck — try a different element or go back to search"
            continue
        last_sig, waste = sig, 0
        history.append(json.dumps(act))

        try:
            if a == "done":
                answer = maybe_save(goal, (act.get("answer") or "").strip() or last_text[:400])
                completed = True
                sit_by_answer(page, answer, f"found it! 🦴 {answer[:60]}")   # highlight the answer + sit by it
                break
            elif a == "search" and (act.get("query") or "").strip():
                query = act["query"].strip()
                results = web_search(query)               # REAL web search (SearXNG, no captcha)
                # SNIPPET-FIRST: the answer is often already in the result snippets (version numbers,
                # product sites, simple facts) — read them before we even navigate.
                if results:
                    blob = "\n".join(f"- {r['title']}: {r['content']}" for r in results if r["content"])
                    got = extract_answer(goal, blob) if blob else ""
                    if got:
                        answer, completed = maybe_save(goal, got), True
                        sh.dog_action = json.dumps({"action": "done", "answer": answer})[:160]
                        update_pet(page, f"found it in the results 🦴 {got[:50]}", None)
                        print(f"step {step}: AUTO-FINISH (snippet) {answer[:70]}", flush=True)
                        break
                    target = results[0]["url"]
                else:
                    target = wiki_top(query)              # fallback when SearXNG is down
                if not target:
                    with sh.lock:
                        sh.guidance = f"no page found for '{query}' — try a different search query"
                    continue
                page.goto(target, wait_until="domcontentloaded", timeout=30000)
                visited.add(_norm(target))
                try:
                    page.wait_for_load_state("networkidle", timeout=6000)
                except Exception:
                    pass
                update_pet(page, f"reading {target.split('//')[-1][:38]} 🐾", None)
                # SENSE: we're on the top result → read the answer straight off it instead of wandering
                try:
                    page_text = page.evaluate(BODYTEXT_JS) or ""
                except Exception:
                    page_text = ""
                got = extract_answer(goal, page_text)
                if got:
                    answer, completed = maybe_save(goal, got), True
                    sit_by_answer(page, got, f"found it! 🦴 {got[:60]}")   # highlight + sit next to it
                    break
                with sh.lock:
                    sh.guidance = "you're on the top result — the answer is in the PAGE TEXT; read it and reply done"
            elif a == "goto" and act.get("url"):
                if re.search(r"(google|bing|duckduckgo|yahoo|ecosia|baidu)\.", act["url"], re.I):
                    with sh.lock:
                        sh.guidance = 'search engines block bots — use {"action":"search","query":"..."} instead of a search engine'
                    continue
                if _norm(act["url"]) in visited:     # already been there this run → don't re-explore
                    with sh.lock:
                        sh.guidance = "you already explored that page and it had nothing — pick a NEW path"
                    continue
                page.goto(act["url"], wait_until="domcontentloaded", timeout=30000)
            elif a == "save":
                path = do_save(act, last_text)
                with sh.lock:
                    sh.finding = f"saved to {path}"
                update_pet(page, f"saved → {os.path.basename(path)} 🦴", None)
            elif a in ("type", "click") and idx is not None:
                sel = f'[data-tama-idx="{idx}"]'
                try:
                    page.evaluate(HIGHLIGHT_JS, idx)
                except Exception:
                    pass
                page.wait_for_timeout(250)
                if a == "type":
                    page.fill(sel, act.get("text", ""), timeout=8000)
                    page.press(sel, "Enter")
                else:
                    page.click(sel, timeout=8000)
                page.wait_for_load_state("domcontentloaded", timeout=15000)
                try:
                    page.wait_for_load_state("networkidle", timeout=6000)
                except Exception:
                    pass
            elif a == "scroll":
                page.mouse.wheel(0, 700)
        except Exception as e:
            if page.is_closed():
                return {"closed": True, "completed": completed, "answer": answer, "steps": step, "text": last_text}
            print(f"  action failed: {e}", flush=True)
            with sh.lock:
                sh.guidance = sh.guidance or f"that action failed ({str(e)[:50]}); try a different element"

    return {"completed": completed, "answer": answer, "steps": step, "text": last_text}


def wait_for_nudge(page, sh, idle_max):
    """The dog rests but stays alive after a task — keep the window open, watch for a nudge.
    Returns (guidance, stopped, closed)."""
    t0 = time.time()
    while time.time() - t0 < idle_max:
        if page.is_closed():
            return (None, False, True)
        g, stop, _pause = read_human_nudge()
        pg, pstop, _pp = read_page_action(page)     # pet pills work while it's sitting idle too
        if stop or pstop:
            return (None, True, False)
        g = g or pg
        if g:
            return (g, False, False)
        snap_shot(page)
        write_state(sh, url=(page.url if not page.is_closed() else ""))
        time.sleep(1.2)
    return (None, False, False)   # idle timeout → wind down


def run(task, start_url, max_steps, headless):
    from playwright.sync_api import sync_playwright

    os.makedirs(BDIR, exist_ok=True)
    sh = Shared(task)
    last = {"ok": False, "result": "", "steps": 0}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=headless, slow_mo=int(os.environ.get("TAMA_BROWSER_SLOWMO", "350")),
            args=["--new-window", "--window-position=80,80", "--window-size=1280,900",
                  "--disable-features=CalculateNativeWinOcclusion"])
        page = browser.new_page(no_viewport=True)
        global _LIVE_PAGE, _LIVE_SH
        _LIVE_PAGE, _LIVE_SH = page, sh           # let deep search helpers stream to the live view
        try:
            page.add_init_script(PET_INIT_BODY)   # the pet rides along on every page
        except Exception:
            pass
        try:
            page.bring_to_front()
        except Exception:
            pass
        if start_url:
            try:
                page.goto(start_url, wait_until="domcontentloaded", timeout=30000)
            except Exception:
                pass
        try:
            page.evaluate(PET_INIT_BODY)          # ensure the pet is on the very first page too
        except Exception:
            pass

        if MIND_ON:
            threading.Thread(target=subconscious_loop, args=(sh,), daemon=True).start()

        goal, ended = task, "idle-timeout"
        visited = set()        # pages explored THIS run — the dog won't loop back to them
        while True:
            if page.is_closed():
                ended = "closed"; break
            with sh.lock:
                sh.status = "running"
            m = run_mission(page, sh, goal, max_steps, visited)
            ans = ((m.get("answer") or "").strip() or (m.get("text") or "")[:400]).strip()
            with sh.lock:
                if ans:
                    sh.finding = ans
                # GLASS BRAIN: finalize a SINGLE-hop board (multi-hop already finalized its own chain)
                if sh.chain and sh.chain.get("kind") == "single":
                    src = page.url if not page.is_closed() else ""
                    done = bool(m.get("completed") and ans)
                    sh.chain.update({"status": "done" if done else "failed", "final": ans,
                                     "hops": [{"i": 1, "q": goal, "answer": ans, "source": src, "by": "Scout",
                                               "favicon": _favicon(src), "state": "done" if ans else "miss"}]})
            write_state(sh, url=(page.url if not page.is_closed() else ""))

            # THE PACK — the SKEPTIC double-checks the answer against a real page and self-heals if wrong.
            # (Skip for page-finds: find_page already verified the page by navigating to it.)
            _kind = (sh.chain or {}).get("kind")
            if (os.environ.get("TAMA_PACK", "0") == "1" and _kind != "findpage"
                    and m.get("completed") and ans and not page.is_closed()):
                with sh.lock:
                    # For a multi-hop answer, verify the LAST sub-question (a clean single lookup) — not
                    # the whole chained goal, which no single page can answer (that's why we decomposed).
                    verify_q = goal
                    if sh.chain and sh.chain.get("kind") == "multi" and sh.chain.get("hops"):
                        verify_q = sh.chain["hops"][-1].get("q") or goal
                    if sh.chain:
                        sh.chain["skeptic"] = {"by": "Skeptic", "state": "checking"}
                write_state(sh, url=page.url)
                sk = skeptic_check(page, verify_q, ans, visited)
                # The Skeptic is a SECOND OPINION — it flags by default and never silently corrupts a good
                # answer (it once "fixed" a correct 3.14 → the dev-branch 3.16). Only let it overwrite the
                # answer when self-heal is explicitly opted in AND it has a clean concise correction.
                if (os.environ.get("TAMA_SKEPTIC_HEAL", "0") == "1"
                        and sk.get("verdict") == "suspect" and sk.get("correction")):
                    ans = maybe_save(goal, sk["correction"])
                with sh.lock:
                    sh.finding = ans
                    if sh.chain:
                        sh.chain["skeptic"] = sk
                        sh.chain["final"] = ans
                last = {"ok": True, "result": ans, "steps": m.get("steps", 0)}
                write_state(sh, url=(page.url if not page.is_closed() else ""))
            last = {"ok": bool(m.get("completed") and ans), "result": sh.finding, "steps": m.get("steps", 0)}
            if m.get("closed"):
                ended = "closed"; break
            if m.get("stop"):
                ended = "stopped"; break
            # mission finished (or you told it to SIT) — STAY OPEN and idle; a nudge starts the next one
            sat = m.get("pause")
            with sh.lock:
                sh.status = "idle"
                sh.dog_action = "🪑 sitting — nudge me" if sat else "waiting — nudge me to keep going 🦴"
            write_state(sh, url=(page.url if not page.is_closed() else ""))
            if not page.is_closed():
                if m.get("completed"):
                    update_pet_say(page, "found it 🦴 — nudge me for more")   # stay sitting by the highlighted answer
                else:
                    update_pet(page, "sitting 🪑 — tell me what next" if sat else "done! nudge me to keep going 🦴", None)
            g, stopped, closed = wait_for_nudge(page, sh, IDLE_MAX)
            if closed:
                ended = "closed"; break
            if stopped:
                ended = "stopped"; break
            if g is None:
                ended = "idle-timeout"; break
            goal = g     # the human's nudge becomes the next fetch

        with sh.lock:
            sh.stop = True
            sh.status = "closed" if ended == "closed" else "stopped" if ended in ("stopped", "idle-timeout") else "done"
        write_state(sh)
        # only WE close the browser if you called it off or it idled out; if you closed the window
        # yourself ("closed"), leave it — that's you closing it, as you wanted.
        if ended in ("stopped", "idle-timeout"):
            try:
                browser.close()
            except Exception:
                pass

    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    # Start BLANK on purpose: a Wikipedia search box tempts the small model to type into it and get
    # stuck on Special:Search listing pages. With no page, its only move is the real `search` action.
    ap.add_argument("--start-url", default=os.environ.get("TAMA_BROWSER_START_URL", "about:blank"))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("TAMA_BROWSER_MAX_STEPS", "12")))
    ap.add_argument("--headless", action="store_true",
                    default=os.environ.get("TAMA_BROWSER_HEADLESS", "0") == "1")
    ap.add_argument("--race", action="store_true", help="Race the Giant: a bigger model answers from memory")
    ap.add_argument("--pack", action="store_true", help="The Pack: a Skeptic double-checks & self-heals the answer")
    args = ap.parse_args()
    if args.race:
        os.environ["TAMA_RACE"] = "1"
    if args.pack:
        os.environ["TAMA_PACK"] = "1"
    start = "" if re.search(r"https?://", args.task) else args.start_url
    try:
        payload = run(args.task, start, args.max_steps, args.headless)
        # MANDATORY GATE: no fabricated/dead link ever reaches the user, whichever path produced it.
        try:
            payload["result"] = verify_urls_final(args.task, payload.get("result", ""))
        except Exception as e:
            print(f"  verify gate skipped: {e}", flush=True)
    except Exception as e:
        payload = {"ok": False, "result": f"ERROR: dog-fetcher crashed: {e.__class__.__name__}: {e}", "steps": 0}
    print("BROWSER_RESULT:" + json.dumps(payload), flush=True)
    sys.exit(0 if payload.get("ok") else 1)


if __name__ == "__main__":
    main()
