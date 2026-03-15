# MCP 新手一键示例（Python）

这个目录是一个最小可运行的 MCP Server。

## 你会得到什么

- 一个本地 `stdio` MCP 服务：`server.py`
- 5 个可调用工具：`hello`、`hello_with_meta`、`add`、`now`、`count_chars`

## 1. 安装

在项目根目录执行：

```bash
python -m venv .venv-mcp
source .venv-mcp/bin/activate
pip install -r mcp_starter/requirements.txt
```

## 2. 本地调试（可选，但推荐）

```bash
mcp dev mcp_starter/server.py
```

这会启动 MCP Inspector，方便你先确认工具能正常调用。

## 3. 接入客户端

把下面配置里的路径替换成你自己的绝对路径：

- Python 路径：`/home/wanglindengo/PycharmProjects/nlptest/.venv-mcp/bin/python`
- Server 路径：`/home/wanglindengo/PycharmProjects/nlptest/mcp_starter/server.py`

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "starter-mcp": {
      "command": "/home/wanglindengo/PycharmProjects/nlptest/.venv-mcp/bin/python",
      "args": [
        "/home/wanglindengo/PycharmProjects/nlptest/mcp_starter/server.py"
      ]
    }
  }
}
```

### Cursor (`~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "starter-mcp": {
      "command": "/home/wanglindengo/PycharmProjects/nlptest/.venv-mcp/bin/python",
      "args": [
        "/home/wanglindengo/PycharmProjects/nlptest/mcp_starter/server.py"
      ]
    }
  }
}
```

## 4. 验证是否成功

在客户端里让模型调用：

- `hello("小白")`
- `hello_with_meta("小白")`（并在 Tool-specific Metadata 里填 `tenant=acme`、`requestId=req-001`）
- `add(3, 5)`
- `now()`
- `count_chars("你好MCP")`

能返回结果就说明你已经成功跑通一个 MCP 了。
