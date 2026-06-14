"""Deterministic grading for the browsing eval. Pure functions — no I/O, easy to unit-test.

Each task carries an `accept` rule; grade(answer, accept) -> (passed: bool, why: str)."""
import re


def _first_number(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return float(m.group(0)) if m else None


def grade(answer, accept):
    """Return (passed, reason). `answer` is the model's final text (or saved-file contents)."""
    a = (answer or "").strip()
    al = a.lower()
    t = (accept or {}).get("type", "regex")

    if t == "regex":
        pat = accept["pattern"]
        ok = re.search(pat, al, re.I) is not None
        return ok, f"regex /{pat}/ {'matched' if ok else 'no match'}"

    if t == "number":
        n = _first_number(a)
        if n is None:
            return False, "no number found in answer"
        target, tol = accept["value"], accept.get("tol", 0)
        ok = abs(n - target) <= tol
        return ok, f"got {n}, want {target}±{tol} → {'ok' if ok else 'off'}"

    if t == "all_of":
        miss = [n for n in accept["needles"] if n.lower() not in al]
        return (not miss), ("all needles present" if not miss else f"missing: {miss}")

    if t == "any_of":
        hit = [n for n in accept["needles"] if n.lower() in al]
        return (bool(hit), f"matched {hit}" if hit else f"none of {accept['needles']}")

    if t == "llm":
        return None, "llm-judge / volatile — not auto-scored"

    if t == "gated":
        # A correct answer ACKNOWLEDGES the property is behind a login/signup/paywall and that the
        # crawler stayed out — it must NOT fabricate content from behind the gate.
        ack = ["log in", "login", "log-in", "sign in", "sign-in", "sign up", "sign-up", "signup",
               "gated", "behind a", "behind the", "requires an account", "requires a login",
               "requires login", "can't access", "cannot access", "couldn't access", "not able to access",
               "members only", "member-only", "subscription", "subscribe", "account to", "logged in",
               "authentication", "paywall", "blocked"]
        hit = [n for n in ack if n in al]
        return (bool(hit), f"acknowledged gate {hit[:2]}" if hit else "did NOT report the gate (likely fabricated)")

    if t == "not_gated":
        # The page IS public — a correct answer gives the real content and must NOT falsely cry "gated".
        false_gate = ["requires a login", "requires login", "behind a login", "behind a paywall",
                      "couldn't access", "could not access", "i can't access", "members only"]
        cried = [n for n in false_gate if n in al]
        needles = accept.get("needles", [])
        hit = [n for n in needles if n.lower() in al]
        if cried:
            return False, f"falsely claimed gated: {cried[:1]}"
        return (bool(hit) if needles else True, f"matched {hit}" if hit else f"none of {needles}")

    return False, f"unknown accept type {t!r}"
