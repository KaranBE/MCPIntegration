"""
MCP Client Manager
==================
Sync wrapper around the async MCP python SDK client, managing a background thread and loop.
Provides access to MCP tools and resources without requiring async code patterns in the caller.
"""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClientManager:
    """
    Manages a persistent connection to the MCP server.
    Runs an asynchronous event loop in a background thread to handle stdio communication.
    """

    def __init__(self, server_script: str = "filesystem_mcp_server.py"):
        self.server_script = str(Path(server_script).resolve())
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        
        self.session: Optional[ClientSession] = None
        self.client_context = None
        self._connected = threading.Event()
        
        # Connect to the server
        try:
            future = asyncio.run_coroutine_threadsafe(self._connect(), self.loop)
            # Wait for connection to establish (timeout 15 seconds)
            future.result(timeout=15.0)
        except Exception as e:
            self.close()
            raise RuntimeError(f"Failed to connect to MCP server: {str(e)}")

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _connect(self):
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[self.server_script],
            env=os.environ.copy()
        )
        
        # Enter stdio client context
        self.client_context = stdio_client(server_params)
        read, write = await self.client_context.__aenter__()
        
        # Initialize session
        self.session = ClientSession(read, write)
        await self.session.__aenter__()
        await self.session.initialize()
        self._connected.set()

    def call_tool(self, name: str, arguments: Optional[dict] = None) -> Any:
        """
        Synchronously invoke an MCP tool.
        """
        if not self._connected.is_set():
            raise RuntimeError("MCP Client is not connected to server.")
        
        coro = self._call_tool_async(name, arguments)
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    async def _call_tool_async(self, name: str, arguments: Optional[dict]) -> Any:
        result = await self.session.call_tool(name, arguments or {})
        
        if hasattr(result, "isError") and result.isError:
            texts = []
            if result.content:
                for c in result.content:
                    if hasattr(c, "text"):
                        texts.append(c.text)
                    elif isinstance(c, dict) and "text" in c:
                        texts.append(c["text"])
            full_text = "\n".join(texts)
            raise RuntimeError(f"MCP Tool '{name}' failed: {full_text}")
            
        # Parse contents individually to preserve list mapping (if FastMCP returned multiple contents)
        parsed_contents = []
        if result.content:
            for c in result.content:
                text = ""
                if hasattr(c, "text"):
                    text = c.text
                elif isinstance(c, dict) and "text" in c:
                    text = c["text"]
                
                if text:
                    try:
                        parsed_contents.append(json.loads(text))
                    except Exception:
                        parsed_contents.append(text)

        # List of tool names that are expected to return a list
        list_tools = {"list_resumes", "list_job_descriptions", "watch_directory"}

        if name in list_tools:
            # Always return a list
            if len(parsed_contents) == 1 and isinstance(parsed_contents[0], list):
                return parsed_contents[0]
            return parsed_contents

        # For other tools, return single element if only one content is returned
        if not parsed_contents:
            return None
        if len(parsed_contents) == 1:
            return parsed_contents[0]
        return parsed_contents

    def read_resource(self, uri: str) -> str:
        """
        Synchronously read an MCP resource.
        """
        if not self._connected.is_set():
            raise RuntimeError("MCP Client is not connected to server.")
            
        coro = self._read_resource_async(uri)
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()

    async def _read_resource_async(self, uri: str) -> str:
        result = await self.session.read_resource(uri)
        if not result.contents:
            return ""
            
        texts = []
        for c in result.contents:
            if hasattr(c, "text"):
                texts.append(c.text)
            elif isinstance(c, dict) and "text" in c:
                texts.append(c["text"])
                
        return "\n".join(texts)

    def close(self):
        """
        Disconnect from the server and terminate the background thread.
        """
        if self._connected.is_set():
            future = asyncio.run_coroutine_threadsafe(self._disconnect(), self.loop)
            try:
                future.result(timeout=5.0)
            except Exception:
                pass
        
        # Stop loop and join thread
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive():
            self.thread.join(timeout=3.0)

    async def _disconnect(self):
        self._connected.clear()
        try:
            if self.session:
                await self.session.__aexit__(None, None, None)
        except Exception:
            pass
        try:
            if self.client_context:
                await self.client_context.__aexit__(None, None, None)
        except Exception:
            pass
