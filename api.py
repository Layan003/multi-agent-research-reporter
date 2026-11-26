"""FastAPI backend for the research agent.

Run:  uvicorn api:app --reload

A report takes 1-3 minutes, so the API never makes the client wait:
  POST /reports                -> starts a run in the background, returns its id
  GET  /reports/{id}           -> status + report (the UI polls this)
  POST /reports/{id}/review    -> approve, or send feedback (resumes the run)
"""
import threading
import uuid
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

from graph import build_graph

app = FastAPI(title="ScholarGraph API")
graph = build_graph()

# Runs in progress in THIS process, and errors from failed runs.
# (Finished/paused runs live in the SQLite checkpointer, so they survive a restart.)
_lock = threading.Lock()
_running: set[str] = set()
_errors: dict[str, str] = {}


class StartRequest(BaseModel):
    topic: str


class ReviewRequest(BaseModel):
    action: Literal["approve", "revise"]
    feedback: str = ""


def _config(report_id: str) -> dict:
    return {"configurable": {"thread_id": report_id}}


def _run(report_id: str, graph_input) -> None:
    """Runs the graph until it pauses for review or finishes. Called in a background thread."""
    try:
        graph.invoke(graph_input, _config(report_id))
    except Exception as e:  # keep the error so the UI can show it
        with _lock:
            _errors[report_id] = f"{type(e).__name__}: {e}"
    finally:
        with _lock:
            _running.discard(report_id)


@app.post("/reports")
def start_report(req: StartRequest, background: BackgroundTasks):
    topic = req.topic.strip()
    if not topic:
        raise HTTPException(400, "Topic is empty")

    report_id = uuid.uuid4().hex[:12]
    with _lock:
        _running.add(report_id)
    background.add_task(_run, report_id, {"topic": topic, "revision": 0})
    return {"id": report_id}


@app.get("/reports/{report_id}")
def get_report(report_id: str):
    with _lock:
        running = report_id in _running
        error = _errors.get(report_id)

    snapshot = graph.get_state(_config(report_id))
    values = snapshot.values or {}

    if not values and not running and not error:
        raise HTTPException(404, "Report not found")

    if error:
        status = "error"
    elif running:
        status = "running"
    elif snapshot.interrupts:
        status = "waiting_review"
    elif snapshot.next:
        status = "stopped"      # the server stopped mid-run; it can be restarted with /resume
    else:
        status = "done"

    return {
        "id": report_id,
        "status": status,
        "current_step": snapshot.next[0] if snapshot.next else None,
        "topic": values.get("topic"),
        "questions": values.get("research_questions", []),
        "report": values.get("report"),
        "critique": values.get("critique"),
        "revision": values.get("revision", 0),
        "error": error,
    }


@app.post("/reports/{report_id}/review")
def review_report(report_id: str, req: ReviewRequest, background: BackgroundTasks):
    snapshot = graph.get_state(_config(report_id))
    if not snapshot.interrupts:
        raise HTTPException(409, "This report is not waiting for review")
    if req.action == "revise" and not req.feedback.strip():
        raise HTTPException(400, "Feedback is empty")

    with _lock:
        _running.add(report_id)
        _errors.pop(report_id, None)
    resume = {"action": req.action, "feedback": req.feedback.strip()}
    background.add_task(_run, report_id, Command(resume=resume))
    return {"id": report_id, "status": "running"}


@app.post("/reports/{report_id}/resume")
def resume_report(report_id: str, background: BackgroundTasks):
    """Continue a run that stopped or failed, from its last saved step."""
    snapshot = graph.get_state(_config(report_id))
    if not snapshot.next or snapshot.interrupts:
        raise HTTPException(409, "Nothing to resume")

    with _lock:
        _running.add(report_id)
        _errors.pop(report_id, None)
    background.add_task(_run, report_id, None)   # None = continue from the checkpoint
    return {"id": report_id, "status": "running"}
