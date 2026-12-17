from typing import Any, TypedDict


class ResumeState(TypedDict, total=False):
    resume_path: str
    resume_text: str
    job_description: str
    github_username: str
    output_pdf_path: str

    profile_info: dict[str, Any]
    jd_requirements: list[str]
    resume_skills: list[str]

    all_repos: list[dict[str, Any]]
    selected_repos: list[dict[str, Any]]
    github_skills: list[str]
    verified_skills: list[str]

    draft_summary: str
    draft_projects: list[dict[str, Any]]

    judge_feedback: str
    is_approved: bool
    revision_count: int
    max_revisions: int

    pdf_path: str
