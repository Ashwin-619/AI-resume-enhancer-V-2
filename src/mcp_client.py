import asyncio
import base64
import json
import os
from typing import Any

from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MAX_README_CHARS = 5000


def _parse_tool_output(raw: Any) -> Any:
    if isinstance(raw, list):
        texts = [
            block.get("text", "")
            for block in raw
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if texts:
            raw = "\n".join(texts)
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _decode_readme(payload: Any) -> str:
    data = _parse_tool_output(payload)
    if isinstance(data, dict):
        content = data.get("content", "")
        if data.get("encoding") == "base64" and isinstance(content, str):
            try:
                content = base64.b64decode(content).decode("utf-8", errors="replace")
            except Exception:
                pass
        return str(content)[:MAX_README_CHARS]
    if isinstance(data, str):
        return data[:MAX_README_CHARS]
    return ""


async def _fetch_single_readme(
    get_file_tool: Any, owner: str, repo_name: str, sem: asyncio.Semaphore
) -> str:
    async with sem:
        for path in ("README.md", "readme.md"):
            try:
                raw = await get_file_tool.ainvoke(
                    {"owner": owner, "repo": repo_name, "path": path}
                )
                text = _decode_readme(raw)
                if text:
                    return text
            except Exception:
                continue
        return ""


async def fetch_public_repos_with_readmes(
    username: str, token: str | None = None
) -> list[dict[str, Any]]:
    gh_token = token or os.getenv("GITHUB_TOKEN") or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
    env = {**os.environ}
    if gh_token:
        env["GITHUB_PERSONAL_ACCESS_TOKEN"] = gh_token

    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-github"],
        env=env,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name: t for t in await load_mcp_tools(session)}

            search_tool = tools.get("search_repositories")
            get_file_tool = tools.get("get_file_contents")
            if not search_tool:
                raise RuntimeError("GitHub MCP server missing 'search_repositories' tool.")

            raw_repos = await search_tool.ainvoke(
                {"query": f"user:{username} is:public", "perPage": 100}
            )
            parsed = _parse_tool_output(raw_repos)
            items = parsed.get("items", []) if isinstance(parsed, dict) else (
                parsed if isinstance(parsed, list) else []
            )
            public_repos = [r for r in items if isinstance(r, dict) and not r.get("private", False)]

            sem = asyncio.Semaphore(5)

            async def _enrich(repo: dict[str, Any]) -> dict[str, Any]:
                full_name = repo.get("full_name", "")
                owner = (
                    repo.get("owner", {}).get("login")
                    if isinstance(repo.get("owner"), dict)
                    else username
                ) or username
                name = repo.get("name") or (full_name.split("/")[-1] if "/" in full_name else "")
                readme = ""
                if get_file_tool and name:
                    readme = await _fetch_single_readme(get_file_tool, owner, name, sem)
                return {
                    "name": name,
                    "full_name": full_name or f"{owner}/{name}",
                    "description": repo.get("description") or "",
                    "html_url": repo.get("html_url") or "",
                    "language": repo.get("language") or "",
                    "stargazers_count": repo.get("stargazers_count", 0),
                    "topics": repo.get("topics") or [],
                    "readme": readme,
                }

            return list(await asyncio.gather(*(_enrich(r) for r in public_repos)))
