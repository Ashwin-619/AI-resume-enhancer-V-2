import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.graph.builder import compiled_graph, configure_langsmith

OUTPUT_DIR = Path("outputs")
UPLOAD_DIR = OUTPUT_DIR / "uploads"


class ApproveSkillsRequest(BaseModel):
    verified_skills: list[str] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    async with compiled_graph("checkpoints.db") as graph:
        app.state.graph = graph
        yield


app = FastAPI(title="AI Resume Tailor with GitHub Proof Engine", lifespan=lifespan)


def _build_config(thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        **configure_langsmith(),
    }


def _format_response(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value or {}
        return {
            "thread_id": thread_id,
            "status": "awaiting_approval",
            "resume_skills": payload.get("resume_skills", []),
            "github_skills": payload.get("github_skills", []),
            "selected_repos": [
                {
                    "name": r.get("name", ""),
                    "full_name": r.get("full_name", ""),
                    "html_url": r.get("html_url", ""),
                    "description": r.get("description", ""),
                }
                for r in result.get("selected_repos", [])
            ],
            "message": payload.get("message", "Review and approve verified skills."),
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "verified_skills": result.get("verified_skills", []),
        "draft_summary": result.get("draft_summary", ""),
        "draft_projects": result.get("draft_projects", []),
        "is_approved": result.get("is_approved", False),
        "judge_feedback": result.get("judge_feedback", ""),
        "revision_count": result.get("revision_count", 0),
        "pdf_path": result.get("pdf_path", ""),
        "pdf_url": f"/runs/{thread_id}/pdf",
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs/start")
async def start_run(
    github_username: str = Form(...),
    job_description: str = Form(...),
    resume_text: str = Form(""),
    max_revisions: int = Form(3),
    resume_file: UploadFile | None = File(None),
) -> dict[str, Any]:
    if not resume_file and not resume_text.strip():
        raise HTTPException(
            status_code=400, detail="Provide either a resume file or resume text."
        )

    thread_id = str(uuid.uuid4())
    resume_path = ""
    if resume_file and resume_file.filename:
        safe_name = Path(resume_file.filename).name
        dest = UPLOAD_DIR / f"{thread_id}_{safe_name}"
        dest.write_bytes(await resume_file.read())
        resume_path = str(dest)

    output_pdf = str((OUTPUT_DIR / f"{thread_id}_tailored_resume.pdf").resolve())
    initial_state = {
        "resume_path": resume_path,
        "resume_text": resume_text.strip(),
        "job_description": job_description.strip(),
        "github_username": github_username.strip(),
        "output_pdf_path": output_pdf,
        "revision_count": 0,
        "max_revisions": max_revisions,
    }

    try:
        result = await app.state.graph.ainvoke(initial_state, config=_build_config(thread_id))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _format_response(thread_id, result)


@app.post("/runs/{thread_id}/approve")
async def approve_skills(thread_id: str, body: ApproveSkillsRequest) -> dict[str, Any]:
    verified = [s.strip() for s in body.verified_skills if s.strip()]
    if not verified:
        raise HTTPException(status_code=400, detail="verified_skills cannot be empty.")

    try:
        result = await app.state.graph.ainvoke(
            Command(resume={"verified_skills": verified}),
            config=_build_config(thread_id),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _format_response(thread_id, result)


@app.get("/runs/{thread_id}/pdf")
async def download_pdf(thread_id: str) -> FileResponse:
    snapshot = await app.state.graph.aget_state(_build_config(thread_id))
    state_values = snapshot.values if snapshot else {}
    pdf_path_str = state_values.get("pdf_path") or str(
        (OUTPUT_DIR / f"{thread_id}_tailored_resume.pdf").resolve()
    )
    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Tailored PDF not found.")
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename="tailored_resume.pdf",
    )
