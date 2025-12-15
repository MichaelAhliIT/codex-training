"""
LangChain agent wired to an MCP server that surfaces the Metabase API.

The agent uses the MCP client to call the tools exposed by ``metabase_mcp_server.py``
and routes user requests to the appropriate Metabase endpoint.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from mcp.client.session import ClientSession
from mcp.client.transport import StdioTransport


async def build_mcp_tools() -> list[Tool]:
    """Connect to the MCP server and expose its tools as LangChain tools."""

    transport = StdioTransport("python", "metabase_mcp_server.py")
    session = ClientSession(transport=transport)
    await session.start()
    tools: list[Tool] = []

    for capability in await session.list_tools():
        async def _call_tool(_capability: Any = capability, **kwargs: Any) -> Any:
            return await session.call_tool(_capability.name, kwargs)

        tool = Tool.from_function(
            coroutine=_call_tool,
            name=capability.name,
            description=capability.description or "Metabase tool",
        )
        tools.append(tool)

    return tools


def build_prompt() -> ChatPromptTemplate:
    system = """
You are a Metabase assistant. You have access to tools that call Metabase's API via MCP.
Pick the best tool for the job and return clean, summarized answers. When running SQL,
be sure to pass the database id and query text.
"""
    human = "{input}"
    return ChatPromptTemplate.from_messages([("system", system), ("human", human)])


async def create_agent(llm: Any) -> AgentExecutor:
    tools = await build_mcp_tools()
    prompt = build_prompt()
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


async def main() -> None:
    llm = ChatOpenAI(model="gpt-4o-mini")
    agent = await create_agent(llm)
    response = await agent.ainvoke({"input": "List the current Metabase databases."})
    print(response["output"])


if __name__ == "__main__":
    asyncio.run(main())
