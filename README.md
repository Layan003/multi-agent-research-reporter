# ScholarGraph

A multi-agent research assistant that plans, researches, critiques and writes cited reports, with a human approval step.

```
planner → researcher → writer → critic ──approve──▶ human review ──approve──▶ done
              ▲          ▲        │                      │
              └──research┘rewrite─┘                      └──feedback──▶ writer
```

## Files

| File | What it does |
|---|---|
| `graph.py` | The LangGraph agent: nodes, prompts, routing, SQLite checkpointer |
| `api.py` | FastAPI backend: start a report, check its status, approve or send feedback |
| `ui.py` | Streamlit UI that talks to the API |
| `agent.ipynb` | The notebook used to build and test the agent step by step |

## Setup

Create `.env` with:
```
OPENAI_API_KEY=...
TAVILY_API_KEY=...
```

Install:
```
pip install -r requirements.txt
```

## Run

Terminal 1, the API (docs at http://localhost:8000/docs):
```
python -m uvicorn api:app --port 8000
```

Terminal 2, the UI:
```
python -m streamlit run ui.py
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/reports` | `{"topic": "..."}` → starts a run, returns `{"id": ...}` |
| GET | `/reports/{id}` | Status (`running`, `waiting_review`, `done`, `error`, `stopped`), current step, report |
| POST | `/reports/{id}/review` | `{"action": "approve"}` or `{"action": "revise", "feedback": "..."}` |
| POST | `/reports/{id}/resume` | Continue a run that failed or stopped, from its last saved step |

Runs are saved in `checkpoints.db`, so a report waiting for review survives an API restart.
