"""MCP server: the five tools are registered and forward to the right API paths."""

import asyncio

from fastmcp import Client

from sentinel import mcp_server


def test_tools_are_registered_and_call_the_api(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "_call",
                        lambda path, body=None, timeout=60: calls.append((path, body)) or {"ok": 1})

    async def go():
        async with Client(mcp_server.mcp) as c:   # in-memory transport, no subprocess
            names = {t.name for t in await c.list_tools()}
            await c.call_tool("run_agent", {"scenario": "prior_shift"})
            return names

    names = asyncio.run(go())
    assert names == {"model_health", "drift_report", "simulate_drift", "run_agent",
                     "list_incidents"}
    assert calls == [("/agent/run", {"scenario": "prior_shift", "n_rows": 10_000})]
