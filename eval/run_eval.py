"""Run the browsing eval against the dog-fetcher harness and print a scoreboard.

Each task spawns simple_browser.py as an isolated subprocess (headless, IDLE_MAX=0 so it runs ONE
mission and exits), parses the BROWSER_RESULT line, and grades it with eval/grade.py.

  # baseline: smallest model, no subconscious, on the current harness
  uv run --with playwright==1.55.0 python eval/run_eval.py --model llama3.2:3b

  uv run --with playwright==1.55.0 python eval/run_eval.py --model llama3.1:8b --mind   # 8B + subconscious
  uv run --with playwright==1.55.0 python eval/run_eval.py --only eiffel-year,python-latest --steps 8

Writes a timestamped JSON to eval/results/ and prints per-task PASS/FAIL + tier breakdown.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

from grade import grade

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BROWSER = os.path.join(ROOT, "hound.py")
SAVE_TMP = os.path.join(HERE, "results", "_saves")


def run_task(task, model, mind, steps, timeout):
    """Spawn one headless mission; return (raw_answer, payload, secs)."""
    env = dict(os.environ)
    env["TAMA_BROWSER_MODEL"] = model
    env["TAMA_BROWSER_MIND"] = "1" if mind else "0"
    env["TAMA_BROWSER_IDLE_MAX"] = "0"      # run ONE mission then exit (no idle wait)
    env["TAMA_BROWSER_SLOWMO"] = "0"
    env["TAMA_BROWSER_MAX_STEPS"] = str(steps)
    env["TAMA_BROWSER_HEADLESS"] = "1"
    if task.get("kind") == "save":
        env["TAMA_BROWSER_SAVE_DIR"] = SAVE_TMP
        os.makedirs(SAVE_TMP, exist_ok=True)
        f = os.path.join(SAVE_TMP, task["save_file"])
        if os.path.exists(f):
            os.remove(f)

    cmd = [sys.executable, BROWSER, "--task", task["prompt"], "--headless", "--max-steps", str(steps)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        out = p.stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
    secs = round(time.time() - t0, 1)

    payload = {"ok": False, "result": "", "steps": 0}
    for line in reversed(out.splitlines()):
        if line.startswith("BROWSER_RESULT:"):
            try:
                payload = json.loads(line[len("BROWSER_RESULT:"):])
            except Exception:
                pass
            break

    answer = payload.get("result", "")
    if task.get("kind") == "save":                       # grade the saved FILE, not the chatter
        f = os.path.join(SAVE_TMP, task["save_file"])
        answer = open(f, errors="replace").read() if os.path.exists(f) else ""
    return answer, payload, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--mind", action="store_true", help="enable the deepseek subconscious")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=180, help="per-task seconds")
    ap.add_argument("--only", default="", help="comma-separated task ids")
    ap.add_argument("--tier", default="", help="only run this tier")
    ap.add_argument("--include-live", action="store_true", help="also run volatile llm-judge tasks")
    args = ap.parse_args()

    tasks = yaml.safe_load(open(os.path.join(HERE, "tasks.yaml")))
    if args.only:
        want = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in want]
    if args.tier:
        tasks = [t for t in tasks if str(t["tier"]) == str(args.tier)]
    if not args.include_live:
        tasks = [t for t in tasks if t.get("stable", True)]

    print(f"\n🐕 eval: model={args.model} mind={args.mind} steps={args.steps}  ({len(tasks)} tasks)\n")
    rows, scored_pass, scored_n = [], 0, 0
    for t in tasks:
        ans, payload, secs = run_task(t, args.model, args.mind, args.steps, args.timeout)
        passed, why = grade(ans, t.get("accept", {}))
        mark = "—" if passed is None else ("✅" if passed else "❌")
        if passed is not None:
            scored_n += 1
            scored_pass += 1 if passed else 0
        rows.append({"id": t["id"], "tier": t["tier"], "wiki": t.get("wiki"), "pass": passed,
                     "why": why, "answer": (ans or "")[:160], "steps": payload.get("steps", 0), "secs": secs})
        print(f"  {mark} T{t['tier']} {t['id']:24} {secs:>5}s  {why}")
        print(f"       └ answer: {(ans or '(empty)')[:110]}")

    by_tier = {}
    for r in rows:
        if r["pass"] is None:
            continue
        d = by_tier.setdefault(r["tier"], [0, 0])
        d[1] += 1
        d[0] += 1 if r["pass"] else 0
    print(f"\n  ── SCORE: {scored_pass}/{scored_n} "
          f"({(100*scored_pass/scored_n if scored_n else 0):.0f}%) ──")
    for tier in sorted(by_tier):
        p, n = by_tier[tier]
        print(f"     tier {tier}: {p}/{n}")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.model.replace(":", "-").replace("/", "-") + ("-mind" if args.mind else "")
    outf = os.path.join(HERE, "results", f"{stamp}_{tag}.json")
    json.dump({"model": args.model, "mind": args.mind, "steps": args.steps,
               "score": [scored_pass, scored_n], "by_tier": by_tier, "rows": rows},
              open(outf, "w"), indent=2)
    print(f"\n  wrote {os.path.relpath(outf, ROOT)}\n")


if __name__ == "__main__":
    main()
