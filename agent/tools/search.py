"""Web search tool using the Tavily API (requires TAVILY_API_KEY)."""

import json
import os
import urllib.request

from .registry import tool


@tool()
def web_search(query: str) -> str:
    """Search the web using Tavily and return the top results (title, url, snippet)."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return "Error: TAVILY_API_KEY is not set. Add it to your .env file."

    body = json.dumps({"api_key": key, "query": query, "max_results": 5}).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:  # noqa: BLE001
        return f"Search failed: {e}"

    results = data.get("results", [])
    if not results:
        return f"No results found for '{query}'."

    lines = []
    for r in results:
        lines.append(
            f"- {r.get('title', '')}\n"
            f"  {r.get('url', '')}\n"
            f"  {r.get('content', '')[:200]}"
        )
    return "\n".join(lines)
