import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    draft_resume_sections,
    fetch_gh_repos,
    human_approval,
    judge,
    make_pdf,
    resume_parsing,
    rewriting_resume,
    route_after_judge,
    select_top_projects,
)
from src.graph.state import ResumeState


def configure_langsmith() -> dict[str, Any]:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    project = os.environ.setdefault("LANGCHAIN_PROJECT", "ai-resume-proof-engine")
    return {
        "metadata": {
            "app": "ai-resume-proof-engine",
            "langsmith_project": project,
            "tracing_v2": os.getenv("LANGCHAIN_TRACING_V2", "false"),
        },
        "tags": ["langgraph", "resume-tailor", "github-mcp"],
    }


def build_state_graph() -> StateGraph:
    builder = StateGraph(ResumeState)

    builder.add_node("resume_parsing", resume_parsing)
    builder.add_node("fetch_gh_repos", fetch_gh_repos)
    builder.add_node("select_top_projects", select_top_projects)
    builder.add_node("human_approval", human_approval)
    builder.add_node("draft_resume_sections", draft_resume_sections)
    builder.add_node("judge", judge)
    builder.add_node("rewriting_resume", rewriting_resume)
    builder.add_node("make_pdf", make_pdf)

    builder.add_edge(START, "resume_parsing")
    builder.add_edge(START, "fetch_gh_repos")
    builder.add_edge("resume_parsing", "select_top_projects")
    builder.add_edge("fetch_gh_repos", "select_top_projects")
    builder.add_edge("select_top_projects", "human_approval")
    builder.add_edge("human_approval", "draft_resume_sections")
    builder.add_edge("draft_resume_sections", "judge")
    builder.add_conditional_edges(
        "judge",
        route_after_judge,
        {
            "rewriting_resume": "rewriting_resume",
            "make_pdf": "make_pdf",
        },
    )
    builder.add_edge("rewriting_resume", "draft_resume_sections")
    builder.add_edge("make_pdf", END)

    return builder


@asynccontextmanager
async def compiled_graph(db_path: str = "checkpoints.db") -> AsyncIterator[Any]:
    configure_langsmith()
    builder = build_state_graph()
    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        yield builder.compile(checkpointer=checkpointer)
