import os
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from pypdf import PdfReader
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer

from src.graph.state import ResumeState
from src.mcp_client import fetch_public_repos_with_readmes


class ProfileInfo(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = Field(default_factory=list)


class ParsedResume(BaseModel):
    profile_info: ProfileInfo
    resume_skills: list[str]
    jd_requirements: list[str]


class SelectedProjects(BaseModel):
    selected_repo_names: list[str] = Field(max_length=3)
    github_skills: list[str]


class ProjectDraft(BaseModel):
    name: str
    url: str = ""
    bullets: list[str]


class DraftResume(BaseModel):
    draft_summary: str
    draft_projects: list[ProjectDraft]


class JudgeVerdict(BaseModel):
    is_approved: bool
    feedback: str


def _get_llm() -> ChatGoogleGenerativeAI:
    if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0,
    )


def _read_resume_text(state: ResumeState) -> str:
    path_str = state.get("resume_path", "")
    if path_str:
        path = Path(path_str)
        if path.exists():
            if path.suffix.lower() == ".pdf":
                reader = PdfReader(str(path))
                return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            return path.read_text(encoding="utf-8", errors="replace").strip()
    return state.get("resume_text", "").strip()


def resume_parsing(state: ResumeState) -> dict[str, Any]:
    resume_text = _read_resume_text(state)
    jd = state.get("job_description", "")
    llm = _get_llm().with_structured_output(ParsedResume)
    parsed: ParsedResume = llm.invoke(
        "Extract the candidate's profile info, technical/domain skills from the resume, "
        "and concise key requirements from the job description.\n\n"
        f"RESUME:\n{resume_text}\n\nJOB DESCRIPTION:\n{jd}"
    )
    return {
        "resume_text": resume_text,
        "profile_info": parsed.profile_info.model_dump(),
        "resume_skills": parsed.resume_skills,
        "jd_requirements": parsed.jd_requirements,
    }


async def fetch_gh_repos(state: ResumeState) -> dict[str, Any]:
    repos = await fetch_public_repos_with_readmes(state["github_username"])
    return {"all_repos": repos}


def select_top_projects(state: ResumeState) -> dict[str, Any]:
    all_repos = state.get("all_repos", [])
    jd_reqs = state.get("jd_requirements", [])
    if not all_repos:
        return {"selected_repos": [], "github_skills": []}

    repo_summaries = [
        {
            "name": r.get("name"),
            "full_name": r.get("full_name"),
            "description": r.get("description"),
            "language": r.get("language"),
            "topics": r.get("topics"),
            "readme_excerpt": (r.get("readme") or "")[:1500],
        }
        for r in all_repos
    ]
    llm = _get_llm().with_structured_output(SelectedProjects)
    result: SelectedProjects = llm.invoke(
        "Select up to 3 public repositories that best prove fit for the job requirements, "
        "and extract concrete technical skills evidenced in the repositories.\n\n"
        f"JD REQUIREMENTS:\n{jd_reqs}\n\nREPOSITORIES:\n{repo_summaries}"
    )

    chosen_lower = {name.lower() for name in result.selected_repo_names[:3]}
    selected = [
        r
        for r in all_repos
        if (r.get("name", "").lower() in chosen_lower or r.get("full_name", "").lower() in chosen_lower)
    ][:3]
    return {"selected_repos": selected, "github_skills": result.github_skills}


def human_approval(state: ResumeState) -> dict[str, Any]:
    resume_skills = state.get("resume_skills", [])
    github_skills = state.get("github_skills", [])
    response = interrupt(
        {
            "resume_skills": resume_skills,
            "github_skills": github_skills,
            "message": "Review and approve or edit verified skills.",
        }
    )

    if isinstance(response, dict) and "verified_skills" in response:
        verified = [str(s).strip() for s in response["verified_skills"] if str(s).strip()]
    elif isinstance(response, list):
        verified = [str(s).strip() for s in response if str(s).strip()]
    else:
        verified = list(dict.fromkeys([*resume_skills, *github_skills]))
    return {"verified_skills": verified}


def draft_resume_sections(state: ResumeState) -> dict[str, Any]:
    llm = _get_llm().with_structured_output(DraftResume)
    feedback = state.get("judge_feedback", "")
    prior_section = ""
    if feedback:
        prior_section = (
            f"\nPREVIOUS DRAFT SUMMARY:\n{state.get('draft_summary', '')}\n"
            f"PREVIOUS PROJECT BULLETS:\n{state.get('draft_projects', [])}\n"
            f"JUDGE FEEDBACK TO INCORPORATE:\n{feedback}\n"
        )

    draft: DraftResume = llm.invoke(
        "Write a concise, high-impact tailored resume summary and 2-4 grounded bullets per "
        "selected GitHub project. Every claim must be strictly grounded in the repo READMEs "
        "and verified skills—do not fabricate metrics or technologies.\n\n"
        f"JD REQUIREMENTS:\n{state.get('jd_requirements', [])}\n"
        f"VERIFIED SKILLS:\n{state.get('verified_skills', [])}\n"
        f"SELECTED REPOS:\n{state.get('selected_repos', [])}\n"
        f"{prior_section}"
    )
    return {
        "draft_summary": draft.draft_summary,
        "draft_projects": [p.model_dump() for p in draft.draft_projects],
    }


def judge(state: ResumeState) -> dict[str, Any]:
    llm = _get_llm().with_structured_output(JudgeVerdict)
    verdict: JudgeVerdict = llm.invoke(
        "Evaluate the tailored resume summary and project bullets on: "
        "(1) alignment with JD requirements, (2) clarity and impact, and "
        "(3) strict factual accuracy against the GitHub READMEs and verified skills. "
        "Approve only if all three criteria are strong.\n\n"
        f"JD REQUIREMENTS:\n{state.get('jd_requirements', [])}\n"
        f"VERIFIED SKILLS:\n{state.get('verified_skills', [])}\n"
        f"SELECTED REPOS:\n{state.get('selected_repos', [])}\n"
        f"DRAFT SUMMARY:\n{state.get('draft_summary', '')}\n"
        f"DRAFT PROJECTS:\n{state.get('draft_projects', [])}"
    )
    return {
        "is_approved": verdict.is_approved,
        "judge_feedback": verdict.feedback,
    }


def rewriting_resume(state: ResumeState) -> dict[str, Any]:
    llm = _get_llm().with_structured_output(DraftResume)
    revised: DraftResume = llm.invoke(
        "Revise the resume summary and project bullets to resolve every issue raised in the "
        "judge feedback while keeping every detail strictly faithful to the repo READMEs and "
        "verified skills.\n\n"
        f"JUDGE FEEDBACK:\n{state.get('judge_feedback', '')}\n"
        f"CURRENT SUMMARY:\n{state.get('draft_summary', '')}\n"
        f"CURRENT PROJECTS:\n{state.get('draft_projects', [])}\n"
        f"VERIFIED SKILLS:\n{state.get('verified_skills', [])}\n"
        f"SELECTED REPOS:\n{state.get('selected_repos', [])}"
    )
    return {
        "draft_summary": revised.draft_summary,
        "draft_projects": [p.model_dump() for p in revised.draft_projects],
        "revision_count": state.get("revision_count", 0) + 1,
    }


def route_after_judge(state: ResumeState) -> str:
    if not state.get("is_approved", False) and state.get("revision_count", 0) < state.get(
        "max_revisions", 3
    ):
        return "rewriting_resume"
    return "make_pdf"


def make_pdf(state: ResumeState) -> dict[str, Any]:
    out_path = Path(state.get("output_pdf_path") or "tailored_resume.pdf").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ResumeTitle", parent=styles["Heading1"], fontSize=16, spaceAfter=4
    )
    heading_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14)

    profile = state.get("profile_info", {})
    name = profile.get("name") or state.get("github_username", "Candidate")
    contact_parts = [
        p for p in (profile.get("email"), profile.get("phone"), profile.get("location")) if p
    ] + list(profile.get("links") or [])

    story: list[Any] = [Paragraph(escape(str(name)), title_style)]
    if contact_parts:
        story.append(Paragraph(escape(" | ".join(str(p) for p in contact_parts)), body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Professional Summary", heading_style))
    story.append(Paragraph(escape(state.get("draft_summary", "")), body_style))

    skills = state.get("verified_skills", [])
    if skills:
        story.append(Paragraph("Verified Skills", heading_style))
        story.append(Paragraph(escape(", ".join(skills)), body_style))

    projects = state.get("draft_projects", [])
    if projects:
        story.append(Paragraph("Proof-Backed GitHub Projects", heading_style))
        for proj in projects:
            title = proj.get("name", "Project")
            url = proj.get("url", "")
            header = f"{title} ({url})" if url else title
            story.append(Paragraph(f"<b>{escape(str(header))}</b>", body_style))
            bullets = [
                ListItem(Paragraph(escape(str(b)), body_style))
                for b in proj.get("bullets", [])
                if b
            ]
            if bullets:
                story.append(ListFlowable(bullets, bulletType="bullet", leftIndent=14))
            story.append(Spacer(1, 4))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    doc.build(story)
    return {"pdf_path": str(out_path)}
