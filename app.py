import argparse
import asyncio
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from src.graph.builder import compiled_graph, configure_langsmith


def _read_arg_or_file(value: str) -> str:
    path = Path(value)
    if path.exists() and path.is_file():
        return path.read_text(encoding="utf-8", errors="replace").strip()
    return value


async def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="AI Resume Tailor with GitHub Proof Engine")
    parser.add_argument("--resume", required=True, help="Path to resume PDF or text file")
    parser.add_argument("--jd", required=True, help="Job description text or path to text file")
    parser.add_argument("--github", required=True, help="GitHub username")
    parser.add_argument("--thread-id", default="resume-session-1", help="Checkpoint thread ID")
    parser.add_argument("--out", default="tailored_resume.pdf", help="Output PDF path")
    parser.add_argument("--max-revisions", type=int, default=3, help="Max judge rewrite loops")
    args = parser.parse_args()

    tracing_cfg = configure_langsmith()
    config: dict[str, Any] = {
        "configurable": {"thread_id": args.thread_id},
        **tracing_cfg,
    }

    initial_state = {
        "resume_path": args.resume,
        "job_description": _read_arg_or_file(args.jd),
        "github_username": args.github,
        "output_pdf_path": args.out,
        "revision_count": 0,
        "max_revisions": args.max_revisions,
    }

    async with compiled_graph("checkpoints.db") as graph:
        result = await graph.ainvoke(initial_state, config=config)

        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            resume_skills = payload.get("resume_skills", [])
            github_skills = payload.get("github_skills", [])
            combined = list(dict.fromkeys([*resume_skills, *github_skills]))

            print("\n=== Skill Verification (HITL) ===")
            print(f"Resume skills : {', '.join(resume_skills)}")
            print(f"GitHub skills : {', '.join(github_skills)}")
            print(f"Merged default: {', '.join(combined)}")
            raw = input("Press Enter to approve merged skills, or enter comma-separated skills: ").strip()

            verified = [s.strip() for s in raw.split(",") if s.strip()] if raw else combined
            result = await graph.ainvoke(Command(resume={"verified_skills": verified}), config=config)

        print(f"\nGenerated tailored resume PDF: {result.get('pdf_path')}")


if __name__ == "__main__":
    asyncio.run(main())
