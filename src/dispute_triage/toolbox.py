"""A synchronous handle on an MCP server, so the agent loop can stay plain Python.

The MCP client is async and must be opened and closed in the same task. The
toolbox keeps one background thread whose single task holds the connection
open and serves calls from a queue.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from concurrent.futures import Future
from dataclasses import dataclass

from mcp import Client, StdioServerParameters


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


class ToolError(RuntimeError):
    pass


class McpToolBox:
    def __init__(self, server, timeout: float = 30.0):
        """`server` is an in-memory MCPServer or StdioServerParameters for a subprocess."""
        self._server = server
        self._timeout = timeout
        self._requests: queue.Queue = queue.Queue()
        self._started: Future = Future()
        self._thread: threading.Thread | None = None
        self.specs: list[ToolSpec] = []

    @classmethod
    def over_stdio(cls) -> "McpToolBox":
        return cls(StdioServerParameters(command=sys.executable, args=["-m", "dispute_triage.server"]))

    def __enter__(self) -> "McpToolBox":
        self._thread = threading.Thread(target=lambda: asyncio.run(self._serve()), daemon=True)
        self._thread.start()
        self.specs = self._started.result(timeout=self._timeout)
        return self

    def __exit__(self, *exc) -> None:
        self._requests.put(None)
        if self._thread:
            self._thread.join(timeout=self._timeout)

    async def _serve(self) -> None:
        try:
            async with Client(self._server) as client:
                listed = await client.list_tools()
                self._started.set_result([ToolSpec(t.name, t.description or "", t.input_schema) for t in listed.tools])
                while True:
                    item = await asyncio.to_thread(self._requests.get)
                    if item is None:
                        return
                    name, arguments, reply = item
                    try:
                        reply.set_result(await client.call_tool(name, arguments))
                    except Exception as error:  # passed to the caller's thread
                        reply.set_exception(error)
        except Exception as error:
            if not self._started.done():
                self._started.set_exception(error)

    def call(self, name: str, arguments: dict) -> dict:
        """Call a tool and return its JSON result. Raises ToolError if the tool failed."""
        if self._thread is None:
            raise RuntimeError("use McpToolBox as a context manager")
        reply: Future = Future()
        self._requests.put((name, arguments, reply))
        result = reply.result(timeout=self._timeout)
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            raise ToolError(text or f"tool {name} failed")
        payload = json.loads(text)
        if isinstance(payload, dict) and "error" in payload:
            raise ToolError(payload["error"])
        return payload
