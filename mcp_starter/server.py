#!/usr/bin/env python3
from datetime import datetime
from typing import Annotated, Any

from mcp.server.fastmcp import Context, FastMCP

mcp = FastMCP("starter-mcp")


def _meta_to_dict(ctx: Context | None) -> dict[str, str]:
    """Normalize client metadata from request context to a plain dict."""
    if ctx is None:
        return {}

    request_context = getattr(ctx, "request_context", None)
    meta = getattr(request_context, "meta", None)
    if not meta:
        return {}

    if isinstance(meta, dict):
        return {str(k): str(v) for k, v in meta.items()}

    if hasattr(meta, "model_dump"):
        try:
            dumped = meta.model_dump(exclude_none=True)
            if isinstance(dumped, dict):
                return {str(k): str(v) for k, v in dumped.items()}
        except Exception:
            pass

    if hasattr(meta, "__dict__"):
        values: dict[str, Any] = {
            k: v for k, v in vars(meta).items() if not k.startswith("_")
        }
        if values:
            return {str(k): str(v) for k, v in values.items()}

    return {}


@mcp.tool(description="打招呼，验证 MCP 调用是否正常。")
def hello(name: Annotated[str, "你的名字"] = "world") -> str:
    return f"1你好2，{name}！"


@mcp.tool(description="示例：读取客户端传入的 Tool-specific Metadata。")
def hello_with_meta(
    name: Annotated[str, "你的名字"] = "world",
    ctx: Context | None = None,
) -> str:
    print("yy", type(ctx), ctx)
    meta = _meta_to_dict(ctx)
    tenant = meta.get("tenant", "default")
    request_id = meta.get("requestId", "n/a")
    return f"你好，{name}！tenant={tenant}, requestId={request_id}, meta={meta}"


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
