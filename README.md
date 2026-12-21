# AI Resume Tailor with GitHub Proof Engine

An AI-powered resume tailoring application built with **LangGraph**, **Google Gemini**, and the **GitHub MCP Server**. It parses your resume and target job description, fetches your public GitHub repositories and READMEs concurrently via MCP, lets you verify extracted skills via a Human-in-the-Loop (HITL) checkpoint, iterates through an LLM Judge & Rewriter quality loop, and exports a tailored PDF resume.

## Features

- **Parallel Ingestion (`START` fan-out):** Simultaneously parses the candidate's resume (PDF/TXT) + job description and fetches public GitHub repositories + READMEs (truncated to 5,000 chars each, skipping missing READMEs gracefully) using `@modelcontextprotocol/server-github`.
- **Proof-Backed Project Selection:** Selects up to 3 best-fit repositories for the target job requirements and extracts evidenced technical skills.
- **Persistent Human-in-the-Loop (HITL):** Uses LangGraph `interrupt()` backed by `AsyncSqliteSaver` (`checkpoints.db`) so users can review and edit `resume_skills` and `github_skills` before drafting.
- **Judge & Rewrite Loop:** Evaluates tailored summaries and project bullets for JD alignment, impact, and strict README accuracy, rewriting up to `max_revisions` (default `3`) if needed.
- **Multiple Interfaces:** Run via the **FastAPI** backend + **Streamlit** frontend or directly from the **CLI**.
- **PDF Generation & Tracing:** Renders the final resume with `reportlab` and supports LangSmith tracing (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT`).

## LangGraph Architecture

```mermaid
flowchart TD
    START((START)) --> resume_parsing
    START --> fetch_gh_repos
    resume_parsing --> select_top_projects
    fetch_gh_repos --> select_top_projects
    select_top_projects --> human_approval["human_approval (interrupt)"]
    human_approval --> draft_resume_sections
    draft_resume_sections --> judge
    judge -->|is_approved == False & revision_count < max_revisions| rewriting_resume
    rewriting_resume --> draft_resume_sections
    judge -->|approved or max_revisions reached| make_pdf
    make_pdf --> END((END))
```

## Project Structure

```text
.
├── app.py                  # Async CLI entrypoint
├── backend.py              # FastAPI server wrapping the compiled LangGraph workflow
├── frontend.py             # Streamlit UI communicating with the FastAPI backend
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── src/
    ├── mcp_client.py       # Async GitHub MCP client (@modelcontextprotocol/server-github)
    └── graph/
        ├── state.py        # ResumeState TypedDict
        ├── nodes.py        # Graph nodes, Pydantic schemas, routing, and PDF builder
        └── builder.py      # StateGraph wiring, LangSmith metadata, AsyncSqliteSaver setup
```

## Prerequisites

- **Python 3.10+**
- **Node.js** (provides `npx`, required by `src/mcp_client.py` to launch `@modelcontextprotocol/server-github`)

## Installation

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install Python dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure environment variables by copying `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

   Fill in `.env`:

   | Variable | Description |
   | --- | --- |
   | `GOOGLE_API_KEY` | Google Gemini API key (`GEMINI_API_KEY` is also accepted as a fallback) |
   | `GEMINI_MODEL` | Gemini model name (default: `gemini-2.5-flash`) |
   | `GITHUB_TOKEN` | GitHub Personal Access Token passed to `@modelcontextprotocol/server-github` |
   | `LANGCHAIN_TRACING_V2` | Set to `true` to enable LangSmith tracing (or `false` to disable) |
   | `LANGCHAIN_API_KEY` | LangSmith API key |
   | `LANGCHAIN_PROJECT` | LangSmith project name (default: `ai-resume-proof-engine`) |

## Usage

### Option 1: FastAPI Backend + Streamlit Frontend

1. Start the FastAPI backend:

   ```powershell
   uvicorn backend:app --reload --port 8000
   ```

2. In a second terminal, start the Streamlit frontend:

   ```powershell
   streamlit run frontend.py
   ```

3. Open the local URL shown by Streamlit, enter your GitHub username, upload a resume (`.pdf`/`.txt`) or paste resume text, paste the job description, review/edit the extracted skills at the HITL step, and download the generated PDF.

#### FastAPI Endpoints

- `GET /health` — Health check
- `POST /runs/start` — Multipart form (`github_username`, `job_description`, `max_revisions`, and `resume_file` or `resume_text`); runs until the skill-approval interrupt
- `POST /runs/{thread_id}/approve` — JSON body `{"verified_skills": [...]}`; resumes the graph and completes drafting, judging, and PDF creation
- `GET /runs/{thread_id}/pdf` — Downloads the generated `tailored_resume.pdf`

### Option 2: CLI

Run `app.py` directly from the terminal:

```powershell
python app.py --resume path\to\resume.pdf --jd path\to\jd.txt --github your-github-username --out tailored_resume.pdf
```

Optional flags:

- `--thread-id` (default: `resume-session-1`) — Checkpoint thread ID stored in `checkpoints.db`
- `--max-revisions` (default: `3`) — Maximum judge/rewriter iterations
