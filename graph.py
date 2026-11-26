"""The research agent: planner -> researcher -> writer -> critic -> human review.

Same logic as agent.ipynb, moved into a module so the API can import it.
"""
import operator
import re
import sqlite3
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", timeout=60, max_retries=3)
search_tool = TavilySearch(max_results=5, topic="general")

MAX_REVISIONS = 2


# ---------- State ----------

class AgentState(TypedDict):
    topic: str
    report: str
    research_questions: list[str]
    research_answers: Annotated[list[dict], operator.add]   # {"question", "answer", "sources"}
    decision: str
    critique: str
    follow_up_questions: list[str]
    revision: int
    human_approved: bool


class Critique(BaseModel):
    decision: Literal["approve", "rewrite", "research"] = Field(
        description="approve: report is good. rewrite: facts are fine but writing or "
                    "citations need fixing. research: information is missing or doubtful."
    )
    issues: list[str] = Field(description="Specific problems found. Empty if approved.")
    follow_up_questions: list[str] = Field(
        description="Up to 3 new search questions. Only when decision is 'research'."
    )


# ---------- Helpers ----------

def collect_sources(answers: list[dict]) -> list[str]:
    all_sources = []
    for a in answers:
        for url in a["sources"]:
            if url not in all_sources:
                all_sources.append(url)
    return all_sources


def number_citations(text: str, number: dict[str, int]) -> str:
    def convert(match):
        parts = re.split(r"[;,\s]+", match.group(1).strip())
        if not all(p in number for p in parts):
            return match.group(0)
        return "".join(f"[{number[p]}]" for p in parts)
    return re.sub(r"\[([^\]]+)\]", convert, text)


def format_answers(answers: list[dict], number: dict[str, int]) -> str:
    return "\n\n".join(
        f"### {a['question']}\n{number_citations(a['answer'], number)}"
        for a in answers
    )


# ---------- Prompts ----------

PLANNER_PROMPT = (
    "You are a research planner. Break the user's topic into exactly 4 "
    "specific, non-overlapping research questions that together cover the topic. "
    "Each question should be answerable with a web search. "
    "Return only the questions, one per line, with no numbering or extra text."
)

RESEARCHER_PROMPT = (
    "You are a careful research analyst. Answer the research question using ONLY "
    "the sources provided. Do not use outside knowledge.\n\n"
    "Rules:\n"
    "- After every factual claim, cite its source URL in square brackets, "
    "e.g. [https://example.com].\n"
    "- Include specific facts, numbers and dates where the sources give them.\n"
    "- If sources disagree, say so and cite both.\n"
    "- If the sources don't answer the question, say 'Insufficient information' "
    "and explain what is missing.\n"
    "- Be concise: 150-250 words."
)

WRITER_PROMPT = (
    "You are an expert report writer. Write a clear, well-structured research "
    "report in Markdown on the user's topic, using ONLY the research answers provided.\n\n"
    "Structure:\n"
    "- # Title\n"
    "- ## Executive Summary (3-5 sentences)\n"
    "- ## sections organised by theme (not necessarily one per question)\n"
    "- ## Conclusion\n\n"
    "Rules:\n"
    "- Every factual claim must keep its citation number, e.g. [1] or [2][3]. "
    "Use only the citation numbers that appear in the research answers.\n"
    "- Do not add facts, numbers or sources that are not in the research answers.\n"
    "- Merge overlapping points and note where sources disagree.\n"
    "- If the research answers say 'Insufficient information' on a point, mention the gap "
    "briefly instead of filling it.\n"
    "- Do NOT write a References section; it will be added automatically.\n"
    "- Length: 600-900 words."
)

CRITIC_PROMPT = (
    "You are a strict research editor. Review the report against the research "
    "answers it was based on.\n\n"
    "Check for:\n"
    "- Claims not supported by the research answers\n"
    "- Numbers or statistics that look implausible or misread\n"
    "- Factual claims with no citation\n"
    "- Important parts of the topic that are missing or thin\n"
    "- Weak sources (videos, forums, marketing pages) used for key claims\n\n"
    "Decide:\n"
    "- 'approve' if the report is accurate, well cited and complete. "
    "Do not reject it for minor style issues.\n"
    "- 'rewrite' if the research answers contain what is needed but the report "
    "uses them badly.\n"
    "- 'research' if new information is needed. Give up to 3 specific search questions.\n\n"
    "Each issue must be specific: say which claim or section and what is wrong."
)


# ---------- Nodes ----------

def planner(state: AgentState) -> dict:
    response = llm.invoke([
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=state["topic"]),
    ])
    questions = [q.strip() for q in response.text.split("\n") if q.strip()]
    return {"research_questions": questions[:4]}


def researcher(state: AgentState) -> dict:
    # Second round: research only the critic's follow-up questions
    questions = state.get("follow_up_questions") or state["research_questions"]
    answers = []

    for q in questions:
        results = search_tool.invoke({"query": q})["results"]

        context = "\n\n".join(
            f"Source: {r['url']}\nTitle: {r['title']}\nContent: {r['content']}"
            for r in results
        )

        response = llm.invoke([
            SystemMessage(content=RESEARCHER_PROMPT),
            HumanMessage(content=f"Question: {q}\n\nSources:\n{context}"),
        ])

        answers.append({
            "question": q,
            "answer": response.text,
            "sources": [r["url"] for r in results],
        })

    # Only the NEW answers: the reducer adds them to the existing list
    return {"research_answers": answers, "follow_up_questions": []}


def writer(state: AgentState) -> dict:
    sources = collect_sources(state["research_answers"])
    number = {url: i + 1 for i, url in enumerate(sources)}

    user_msg = (f"Topic: {state['topic']}\n\n"
                f"Research answers:\n\n{format_answers(state['research_answers'], number)}")

    # On a rewrite, include the editor's (or human's) feedback
    if state.get("critique"):
        user_msg += ("\n\nAn editor reviewed your previous draft and found these "
                     f"problems. Fix all of them:\n{state['critique']}")

    response = llm.invoke([
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(content=user_msg),
    ])

    body = response.text
    cited = [(url, n) for url, n in number.items() if f"[{n}]" in body]
    references = "\n".join(f"{n}. {url}" for url, n in cited)

    return {"report": f"{body}\n\n## References\n{references}"}


critic_llm = llm.with_structured_output(Critique)


def critic(state: AgentState) -> dict:
    sources = collect_sources(state["research_answers"])
    number = {url: i + 1 for i, url in enumerate(sources)}

    result = critic_llm.invoke([
        SystemMessage(content=CRITIC_PROMPT),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\n"
            f"Research answers:\n\n{format_answers(state['research_answers'], number)}\n\n"
            f"Report:\n{state['report']}"
        )),
    ])

    return {
        "decision": result.decision,
        "critique": "\n".join(f"- {i}" for i in result.issues),
        "follow_up_questions": result.follow_up_questions if result.decision == "research" else [],
        "revision": state.get("revision", 0) + 1,
    }


def human_review(state: AgentState) -> dict:
    # Nothing with side effects before interrupt(): this node reruns from the top on resume.
    answer = interrupt({
        "report": state["report"],
        "question": "Approve the report, or write feedback for the writer.",
    })

    if answer["action"] == "approve":
        return {"human_approved": True}
    return {"human_approved": False, "critique": f"- Human reviewer: {answer['feedback']}"}


# ---------- Routing ----------

def route_after_critic(state: AgentState) -> str:
    if state["decision"] == "approve" or state["revision"] >= MAX_REVISIONS:
        return "end"
    return "researcher" if state["decision"] == "research" else "writer"


def route_after_human(state: AgentState) -> str:
    return "end" if state.get("human_approved") else "writer"


# ---------- Graph ----------

def build_graph(db_path: str = "checkpoints.db"):
    builder = StateGraph(AgentState)

    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("writer", writer)
    builder.add_node("critic", critic)
    builder.add_node("human_review", human_review)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "writer")
    builder.add_edge("writer", "critic")
    builder.add_conditional_edges(
        "critic", route_after_critic,
        {"researcher": "researcher", "writer": "writer", "end": "human_review"},
    )
    builder.add_conditional_edges(
        "human_review", route_after_human,
        {"writer": "writer", "end": END},
    )

    conn = sqlite3.connect(db_path, check_same_thread=False)
    return builder.compile(checkpointer=SqliteSaver(conn))
