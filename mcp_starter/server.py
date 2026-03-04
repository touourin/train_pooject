#!/usr/bin/env python3
from datetime import datetime
from typing import Annotated

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("starter-mcp")


@mcp.tool(description="打招呼，验证 MCP 调用是否正常。")
def hello(name: Annotated[str, "你的名字"] = "world") -> str:
    return f"1你好2，{name}！"


@mcp.tool(description="计算两个数字之和。")
def add(a: float, b: float) -> float:
    return a + b


@mcp.tool(description="返回当前机器本地时间（ISO 8601 格式）。")
def now() -> str:
    return datetime.now().astimezone().isoformat()


@mcp.tool(description="统计一段文本的字符数。")
def count_chars(text: str) -> int:
    return len(text)


if __name__ == "__main__":
    mcp.run(transport="stdio")
