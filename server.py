"""Tamagotchi — the Glass Brain server.

A tiny, dependency-light web UI that lets you give the hound a question and WATCH it work:
the live browser screen, the multi-hop reasoning board, and the Skeptic's verdict.

It only reads the run-state files the hound streams to `state/browser/` and spawns the hound
as a subprocess. No database, no cloud, no API key.

    uv run uvicorn server:app --port 8770      # then open http://127.0.0.1:8770
    # (or)  uv run python server.py
"""
import json
import os
import subprocess
import sys
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
BROWSER_DIR = os.path.join(ROOT, "state", "browser")
HOUND = os.path.join(ROOT, "hound.py")

app = FastAPI(title="Tamagotchi — Glass Brain")


def _read_state():
    try:
        with open(os.path.join(BROWSER_DIR, "current.json")) as f:
            return json.load(f)
    except Exception:
        return None


@app.get("/")
def index():
    return RedirectResponse("/brain")


@app.get("/brain")
def brain_page():
    """The GLASS BRAIN — a full-screen detective board that animates the hound's reasoning."""
    return FileResponse(os.path.join(WEB, "brain.html"))


@app.get("/api/brain")
def brain_state():
    """The live decompose-chain the board renders (goal → hop cards → final). {} when no session."""
    d = _read_state()
    if not d:
        return JSONResponse({"stale": True, "chain": None, "giant": None})
    stale = (time.time() - d.get("ts", 0)) > 45     # stale → session ended
    return JSONResponse({"stale": stale, "chain": d.get("chain"), "giant": d.get("giant")})


@app.get("/api/browser")
def browser_state():
    """Live state of the running browser session (hound action + subconscious thought + finding)."""
    d = _read_state()
    if not d:
        return JSONResponse({"status": "gone"})
    if (time.time() - d.get("ts", 0)) > 45:
        d["status"] = "gone"
    return JSONResponse(d)


@app.get("/api/browser/shot")
def browser_shot():
    """The hound's current screen (overwritten each step). No-cache so the dashboard sees it live."""
    p = os.path.join(BROWSER_DIR, "shot.png")
    if not os.path.exists(p):
        return PlainTextResponse("no screenshot yet", status_code=404)
    return FileResponse(p, media_type="image/png",
                        headers={"Cache-Control": "no-store, max-age=0"})


class Nudge(BaseModel):
    guidance: str = ""
    decision: str = ""   # "stop" to call the hound off


@app.post("/api/browser/nudge")
def browser_nudge(n: Nudge):
    """Drop a human nudge to the hound mid-run — reaches it the same way the subconscious does."""
    os.makedirs(BROWSER_DIR, exist_ok=True)
    with open(os.path.join(BROWSER_DIR, "reply.json"), "w") as f:
        json.dump({"guidance": n.guidance.strip(), "decision": n.decision}, f)
    return JSONResponse({"ok": True})


def _hound_is_live() -> bool:
    """A session is live only if its PROCESS is actually running — a just-killed hound still leaves a
    fresh current.json timestamp, so the ts alone would 'hand the find to a dead hound'."""
    try:
        r = subprocess.run(["pgrep", "-f", "hound.py"], capture_output=True, text=True, timeout=3)
        return r.returncode == 0 and r.stdout.strip() != ""
    except Exception:
        return False


class FindIn(BaseModel):
    query: str


@app.post("/api/find")
def find_it(f: FindIn):
    """The FIND command. If a session is alive, hand it the new thing to find (it picks it up the
    moment it's idle); otherwise spawn a fresh visible session that hunts for it. Either way the
    /brain board narrates the hunt."""
    q = (f.query or "").strip()
    if not q:
        return JSONResponse({"ok": False, "error": "type what to find"}, status_code=400)
    if _hound_is_live():
        os.makedirs(BROWSER_DIR, exist_ok=True)
        with open(os.path.join(BROWSER_DIR, "reply.json"), "w") as fp:
            json.dump({"guidance": q, "decision": ""}, fp)
        return JSONResponse({"ok": True, "mode": "handed to the hound"})
    env = dict(os.environ)
    env.setdefault("TAMA_BROWSER_MODEL", "llama3.2:3b")
    env.setdefault("TAMA_SHOW", "1")   # watchable mode: the browser visibly performs each search/open
    try:
        subprocess.Popen([sys.executable, HOUND, "--task", q, "--pack"],
                         cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    return JSONResponse({"ok": True, "mode": "sent a new hound"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("TAMA_PORT", "8770")))
