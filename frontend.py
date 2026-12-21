import os

import httpx
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Resume Tailor", page_icon="📄", layout="centered")
st.title("AI Resume Tailor with GitHub Proof Engine")

with st.sidebar:
    backend_url = st.text_input("FastAPI Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")
    max_revisions = st.slider("Max Judge Rewrite Loops", min_value=1, max_value=5, value=3)
    if st.button("Reset Session"):
        for key in ("run_data", "pdf_bytes"):
            st.session_state.pop(key, None)
        st.rerun()

run_data = st.session_state.get("run_data")

if not run_data:
    with st.form("start_form"):
        github_username = st.text_input("GitHub Username", placeholder="octocat")
        resume_file = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"])
        resume_text = st.text_area(
            "Or Paste Resume Text",
            height=150,
            placeholder="Paste your resume text here if not uploading a file...",
        )
        job_description = st.text_area(
            "Job Description",
            height=180,
            placeholder="Paste the target job description...",
        )
        submitted = st.form_submit_button("Analyze Resume & GitHub Repos", type="primary")

    if submitted:
        if not github_username.strip() or not job_description.strip():
            st.error("GitHub username and job description are required.")
        elif not resume_file and not resume_text.strip():
            st.error("Please upload a resume file or paste resume text.")
        else:
            with st.spinner("Parsing resume and fetching GitHub repositories via MCP..."):
                data = {
                    "github_username": github_username.strip(),
                    "job_description": job_description.strip(),
                    "resume_text": resume_text.strip(),
                    "max_revisions": str(max_revisions),
                }
                files = (
                    {
                        "resume_file": (
                            resume_file.name,
                            resume_file.getvalue(),
                            resume_file.type or "application/octet-stream",
                        )
                    }
                    if resume_file
                    else None
                )
                try:
                    resp = httpx.post(
                        f"{backend_url}/runs/start",
                        data=data,
                        files=files,
                        timeout=180.0,
                    )
                    resp.raise_for_status()
                    st.session_state["run_data"] = resp.json()
                    st.rerun()
                except httpx.HTTPError as exc:
                    detail = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
                    st.error(f"Backend error: {detail}")

elif run_data.get("status") == "awaiting_approval":
    st.subheader("Step 2: Verify Skills (Human-in-the-Loop)")

    selected_repos = run_data.get("selected_repos", [])
    if selected_repos:
        st.markdown("**Selected Top GitHub Projects:**")
        for repo in selected_repos:
            label = repo.get("full_name") or repo.get("name")
            url = repo.get("html_url")
            desc = repo.get("description") or "No description"
            st.markdown(f"- [{label}]({url}) — {desc}" if url else f"- **{label}** — {desc}")

    resume_skills = run_data.get("resume_skills", [])
    github_skills = run_data.get("github_skills", [])
    merged = list(dict.fromkeys([*resume_skills, *github_skills]))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Extracted from Resume**")
        st.write(", ".join(resume_skills) or "None")
    with col2:
        st.markdown("**Extracted from GitHub**")
        st.write(", ".join(github_skills) or "None")

    with st.form("approve_form"):
        skills_text = st.text_area(
            "Verified Skills (comma-separated, edit as needed)",
            value=", ".join(merged),
            height=100,
        )
        approve_btn = st.form_submit_button("Approve Skills & Generate PDF", type="primary")

    if approve_btn:
        verified = [s.strip() for s in skills_text.split(",") if s.strip()]
        if not verified:
            st.error("Please provide at least one verified skill.")
        else:
            with st.spinner("Drafting, judging, and rendering tailored resume PDF..."):
                try:
                    thread_id = run_data["thread_id"]
                    resp = httpx.post(
                        f"{backend_url}/runs/{thread_id}/approve",
                        json={"verified_skills": verified},
                        timeout=180.0,
                    )
                    resp.raise_for_status()
                    updated = resp.json()
                    st.session_state["run_data"] = updated

                    pdf_resp = httpx.get(f"{backend_url}{updated['pdf_url']}", timeout=60.0)
                    pdf_resp.raise_for_status()
                    st.session_state["pdf_bytes"] = pdf_resp.content
                    st.rerun()
                except httpx.HTTPError as exc:
                    detail = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
                    st.error(f"Backend error: {detail}")

elif run_data.get("status") == "completed":
    st.success(
        f"Resume ready! Judge approved: {run_data.get('is_approved')} "
        f"(Revisions: {run_data.get('revision_count', 0)})"
    )
    if run_data.get("judge_feedback"):
        with st.expander("Judge Feedback"):
            st.write(run_data["judge_feedback"])

    st.subheader("Tailored Professional Summary")
    st.write(run_data.get("draft_summary", ""))

    st.subheader("Proof-Backed Projects")
    for proj in run_data.get("draft_projects", []):
        name = proj.get("name", "Project")
        url = proj.get("url", "")
        st.markdown(f"**[{name}]({url})**" if url else f"**{name}**")
        for bullet in proj.get("bullets", []):
            st.markdown(f"- {bullet}")

    pdf_bytes = st.session_state.get("pdf_bytes")
    if not pdf_bytes and run_data.get("pdf_url"):
        pdf_resp = httpx.get(f"{backend_url}{run_data['pdf_url']}", timeout=60.0)
        if pdf_resp.is_success:
            pdf_bytes = pdf_resp.content
            st.session_state["pdf_bytes"] = pdf_bytes
    if pdf_bytes:
        st.download_button(
            label="Download Tailored Resume PDF",
            data=pdf_bytes,
            file_name="tailored_resume.pdf",
            mime="application/pdf",
            type="primary",
        )
