"""Multi-agent SOP assistant using LangGraph, LangChain, and OpenAI.

Run:
    uv run python sop_assistant.py "How do I claim travel expenses?"
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


BASE_DIR = Path(__file__).resolve().parent
POLICY_PATH = BASE_DIR / "policy" / "sops.json"
DEPARTMENTS = ("HR", "Finance", "IT")
Route = Literal["intent_classifier", "sop_retrieval", "answer_generator", "__end__"]
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "for",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "my",
    "of",
    "or",
    "should",
    "the",
    "to",
    "was",
    "what",
}


class SopState(TypedDict, total=False):
    """Shared state passed through the supervisor and specialist agents."""

    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    department: str
    sop: dict[str, str]
    answer: str
    next: Route
    completed: list[str]


def _llm(temperature: float = 0.0) -> ChatOpenAI | None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        return None
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


def _completed(state: SopState) -> list[str]:
    return list(state.get("completed", []))


def _tokenize(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOPWORDS
    }


def _load_sops() -> list[dict[str, str]]:
    with POLICY_PATH.open(encoding="utf-8") as file:
        return json.load(file)


@tool
def classify_department(query: str) -> str:
    """Map an employee SOP question to HR, Finance, or IT."""
    model = _llm()
    if model:
        prompt = (
            "Classify this internal SOP question into exactly one department: "
            "HR, Finance, or IT. Return only the department name.\n\n"
            f"Question: {query}"
        )
        response = model.invoke(prompt).content.strip()
        for department in DEPARTMENTS:
            if department.lower() in response.lower():
                return department

    keywords = {
        "HR": {"leave", "holiday", "vacation", "remote", "work", "manager", "employee"},
        "Finance": {"expense", "claim", "invoice", "vendor", "receipt", "purchase", "budget"},
        "IT": {"password", "device", "laptop", "incident", "locked", "credentials", "portal"},
    }
    query_words = _tokenize(query)
    scores = {
        department: len(query_words & department_keywords)
        for department, department_keywords in keywords.items()
    }
    return max(scores, key=scores.get) if max(scores.values()) else "HR"


@tool
def retrieve_sop(department: str, query: str) -> dict[str, str]:
    """Retrieve the most relevant SOP entry for a department and employee question."""
    candidates = [
        sop for sop in _load_sops() if sop["department"].lower() == department.lower()
    ]
    query_words = _tokenize(query)

    def score(sop: dict[str, str]) -> int:
        return len(query_words & _tokenize(f"{sop['title']} {sop['content']}"))

    return max(candidates, key=score) if candidates else {}


@tool
def summarize_sop(query: str, department: str, title: str, content: str) -> str:
    """Generate a concise employee-facing answer from a retrieved SOP entry."""
    model = _llm(temperature=0.2)
    if model:
        prompt = (
            "You are a helpful enterprise SOP assistant. Answer the employee's "
            "question clearly using only the SOP content. Include the department "
            "and SOP title naturally, and do not invent policy.\n\n"
            f"Question: {query}\nDepartment: {department}\nSOP title: {title}\n"
            f"SOP content: {content}"
        )
        return model.invoke(prompt).content.strip()

    return (
        f"For {department}, the relevant SOP is '{title}'. {content} "
        f"Applied to your question: {query}"
    )


def intent_classifier_agent(state: SopState) -> SopState:
    query = state["query"]
    department = classify_department.invoke({"query": query})
    completed = _completed(state)
    completed.append("intent_classifier")
    return {
        "department": department,
        "completed": completed,
        "messages": [AIMessage(content=f"Classified department: {department}")],
    }


def sop_retrieval_agent(state: SopState) -> SopState:
    sop = retrieve_sop.invoke(
        {"department": state["department"], "query": state["query"]}
    )
    completed = _completed(state)
    completed.append("sop_retrieval")
    return {
        "sop": sop,
        "completed": completed,
        "messages": [AIMessage(content=f"Retrieved SOP: {sop.get('title', 'None')}")],
    }


def answer_generator_agent(state: SopState) -> SopState:
    sop = state["sop"]
    answer = summarize_sop.invoke(
        {
            "query": state["query"],
            "department": state["department"],
            "title": sop["title"],
            "content": sop["content"],
        }
    )
    completed = _completed(state)
    completed.append("answer_generator")
    return {
        "answer": answer,
        "completed": completed,
        "messages": [AIMessage(content=answer)],
    }


def supervisor_agent(state: SopState) -> dict[str, Route]:
    """Route each specialist agent in order, then terminate."""
    completed = set(state.get("completed", []))
    if "intent_classifier" not in completed:
        return {"next": "intent_classifier"}
    if "sop_retrieval" not in completed:
        return {"next": "sop_retrieval"}
    if "answer_generator" not in completed:
        return {"next": "answer_generator"}
    return {"next": "__end__"}


def route_from_supervisor(state: SopState) -> Route:
    return state["next"]


def build_sop_agent():
    graph = StateGraph(SopState)
    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("intent_classifier", intent_classifier_agent)
    graph.add_node("sop_retrieval", sop_retrieval_agent)
    graph.add_node("answer_generator", answer_generator_agent)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "intent_classifier": "intent_classifier",
            "sop_retrieval": "sop_retrieval",
            "answer_generator": "answer_generator",
            "__end__": END,
        },
    )
    graph.add_edge("intent_classifier", "supervisor")
    graph.add_edge("sop_retrieval", "supervisor")
    graph.add_edge("answer_generator", "supervisor")
    return graph.compile()


compiled_sop_agent = build_sop_agent()


def ask_sop_agent(compiled_agent, user_query: str) -> str:
    """Friendly helper that accepts a compiled graph and a user query."""
    result = compiled_agent.invoke(
        {"query": user_query, "messages": [HumanMessage(content=user_query)]}
    )
    return result["answer"]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How do I reset my password?"
    print(ask_sop_agent(compiled_sop_agent, question))
