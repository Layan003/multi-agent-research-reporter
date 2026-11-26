"""Streamlit UI for the research agent. Talks to the FastAPI backend.

Run (with the API already running):  streamlit run ui.py
"""
import time

import requests
import streamlit as st

API_URL = "http://localhost:8000"

STEP_LABELS = {
    "planner": "Planning research questions",
    "researcher": "Searching the web and reading sources",
    "writer": "Writing the report",
    "critic": "Critic is reviewing the draft",
    "human_review": "Waiting for your review",
}

st.set_page_config(page_title="ScholarGraph", page_icon="📚", layout="wide")
st.title("📚 ScholarGraph")
st.caption("Planner → researcher → writer → critic → your approval")


def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=15, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Is `uvicorn api:app` running?")
        st.stop()
    if r.status_code >= 400:
        st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        st.stop()
    return r.json()


# ---------- Sidebar: start a report, or open an old one ----------

with st.sidebar:
    st.header("New report")
    with st.form("new_report"):
        topic = st.text_area("Topic", placeholder="e.g. Benefits and risks of intermittent fasting")
        if st.form_submit_button("Start research", type="primary") and topic.strip():
            st.session_state.report_id = api("POST", "/reports", json={"topic": topic})["id"]
            st.rerun()

    st.divider()
    st.header("Open a report")
    old_id = st.text_input("Report ID", help="Paste an ID to reopen a report, even after a restart")
    if st.button("Open") and old_id.strip():
        st.session_state.report_id = old_id.strip()
        st.rerun()


# ---------- Main area ----------

report_id = st.session_state.get("report_id")
if not report_id:
    st.info("Enter a topic in the sidebar to start.")
    st.stop()

data = api("GET", f"/reports/{report_id}")
status = data["status"]

st.subheader(data.get("topic") or "Report")
st.caption(f"Report ID: `{report_id}` · status: **{status}** · critic rounds: {data['revision']}")

if data["questions"]:
    with st.expander("Research questions"):
        for q in data["questions"]:
            st.markdown(f"- {q}")

if status == "running":
    step = STEP_LABELS.get(data["current_step"], "Starting")
    with st.status(f"{step}…", state="running"):
        st.write("This usually takes 1-3 minutes. The page updates by itself.")
    time.sleep(3)
    st.rerun()

elif status == "waiting_review":
    if data["critique"]:
        with st.expander("Notes from the critic / last feedback"):
            st.markdown(data["critique"])

    st.markdown(data["report"])
    st.divider()
    st.subheader("Your review")

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("✅ Approve", type="primary", use_container_width=True):
            api("POST", f"/reports/{report_id}/review", json={"action": "approve"})
            st.rerun()
    with col2:
        feedback = st.text_area("Or ask for changes",
                                placeholder="e.g. Add a section on who should avoid fasting")
        if st.button("✏️ Request changes") and feedback.strip():
            api("POST", f"/reports/{report_id}/review",
                json={"action": "revise", "feedback": feedback})
            st.rerun()

elif status == "done":
    st.success("Report approved.")
    st.download_button("⬇️ Download Markdown", data["report"],
                       file_name=f"report-{report_id}.md", mime="text/markdown")
    st.markdown(data["report"])

elif status in ("error", "stopped"):
    if status == "error":
        st.error(f"The run failed: {data['error']}")
    else:
        st.warning("The run stopped before finishing (for example, the API was restarted).")
    if st.button("🔁 Resume from last step"):
        api("POST", f"/reports/{report_id}/resume")
        st.rerun()
