"""
Metabase MCP server that exposes a lightweight HTTP wrapper for Metabase's REST API.

The server pulls connection details from environment variables to avoid hard-coding
secrets. It keeps a single session token alive and refreshes it automatically when
needed.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Mapping

import httpx
from mcp.server.fastmcp import FastMCP


@dataclass
class MetabaseConfig:
    """Runtime configuration for the Metabase MCP server."""

    base_url: str
    session_token: str | None = None
    username: str | None = None
    password: str | None = None

    @classmethod
    def from_env(cls) -> "MetabaseConfig":
        return cls(
            base_url=os.environ.get("METABASE_URL", "http://localhost:3000"),
            session_token=os.environ.get("METABASE_SESSION"),
            username=os.environ.get("METABASE_USERNAME"),
            password=os.environ.get("METABASE_PASSWORD"),
        )


class MetabaseSession:
    """Helper that manages auth and makes HTTP calls to Metabase."""

    def __init__(self, config: MetabaseConfig) -> None:
        self.config = config
        self._client = httpx.AsyncClient(base_url=config.base_url, timeout=30)
        self._session_id: str | None = config.session_token

    async def ensure_session(self) -> str:
        if self._session_id:
            return self._session_id

        if not self.config.username or not self.config.password:
            raise RuntimeError("METABASE_SESSION or credentials are required")

        response = await self._client.post(
            "/api/session",
            json={"username": self.config.username, "password": self.config.password},
        )
        response.raise_for_status()
        payload = response.json()
        self._session_id = payload.get("id")
        if not self._session_id:
            raise RuntimeError("Metabase did not return a session id")
        return self._session_id

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any] | list[Any]:
        session_id = await self.ensure_session()
        response = await self._client.request(
            method.upper(),
            path,
            params=params,
            json=body,
            headers={"X-Metabase-Session": session_id},
        )
        response.raise_for_status()
        if response.content:
            return response.json()
        return {}

    async def close(self) -> None:
        await self._client.aclose()


config = MetabaseConfig.from_env()
session = MetabaseSession(config)
server = FastMCP("metabase-mcp")


@server.tool()
async def metabase_request(
    method: str,
    path: str,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> str:
    """Call the Metabase REST API using the current session."""

    data = await session.request(method, path, params=params, body=body)
    return json.dumps(data, indent=2, sort_keys=True)


@server.tool()
async def metabase_sql(database_id: int, sql: str) -> str:
    """Run a SQL query through Metabase's /api/dataset endpoint."""

    payload = {
        "database": database_id,
        "type": "native",
        "native": {"query": sql},
    }
    data = await session.request("POST", "/api/dataset", body=payload)
    return json.dumps(data, indent=2, sort_keys=True)


async def _run() -> None:
    try:
        await server.run()
    finally:
        await session.close()


def run() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    run()
