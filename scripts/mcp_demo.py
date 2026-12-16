"""Show the MCP server working without Claude Desktop: start it over stdio (like an AI client
would), list its tools, and call two of them.

Run:  python scripts/mcp_demo.py            (talks to the live Railway API by default)
"""

import asyncio
import json
import sys

from fastmcp import Client

CONFIG = {"mcpServers": {"sentinelai": {"command": sys.executable,
                                        "args": ["-m", "sentinel.mcp_server"]}}}


async def main() -> None:
    async with Client(CONFIG) as client:   # spawns the server as a subprocess, talks JSON-RPC
        tools = await client.list_tools()
        print("Tools the AI assistant can see:")
        for t in tools:
            print(f"  - {t.name}: {t.description.splitlines()[0]}")

        health = await client.call_tool("model_health", {})
        print("\nmodel_health ->", health.data)

        print("\nrun_agent(scenario='concept_drift') ...")
        inc = await client.call_tool("run_agent", {"scenario": "concept_drift"})
        data = inc.data if inc.data is not None else json.loads(inc.content[0].text)
        print(f"  action={data['action']}  v{data['model_version_before']} -> "
              f"v{data['model_version_after']}  reason: {data['reason']}")


if __name__ == "__main__":
    asyncio.run(main())
