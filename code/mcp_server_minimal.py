"""
mcp_server_minimal.py —— 纯标准库手写的最小 MCP Server

遵循 MCP 2026-07-28 规范（无状态版）：
  - 不需要 initialize 握手，每个请求自带 _meta
  - 实现三个方法：server/discover、tools/list、tools/call
  - 传输层用 stdio：从 stdin 逐行读 JSON，往 stdout 逐行写 JSON

用法（一般由 Client 自动启动，不要手动跑）：
  python mcp_server_minimal.py

注意：stdout 只能输出 JSON-RPC 消息，任何调试信息请用 stderr。
"""
import json
import sys

PROTOCOL_VERSION = "2026-07-28"
SERVER_INFO = {"name": "minimal-mcp-server", "version": "1.0.0"}


# ============================================================
# 第 1 部分：真正的工具函数（和 agent_lab.py 完全一样）
# ============================================================

def get_weather(city: str) -> str:
    """查询天气。模拟数据，真实项目里换成天气 API。"""
    fake_db = {
        "北京": "晴，22 摄氏度",
        "上海": "多云，26 摄氏度",
        "深圳": "雷阵雨，30 摄氏度",
    }
    return fake_db.get(city, f"{city}：暂无天气数据")


def calculator(expression: str) -> str:
    """计算器：只接受数字和 +-*/() 运算符。"""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "错误：表达式只能包含数字和运算符"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"计算错误：{exc}"


def search_knowledge(query: str) -> str:
    """从知识库检索（复用之前 rag_lab 的文档）。"""
    import rag_lab
    tf_list, idf = rag_lab.build_index(rag_lab.DOCS)
    hits = rag_lab.retrieve(query, rag_lab.DOCS, tf_list, idf, top_k=1)
    if not hits:
        return "知识库中没有相关资料"
    doc = hits[0][0]
    return f"{doc['title']}：{doc['text']}"


# ============================================================
# 第 2 部分：工具清单（MCP 格式，注意是 inputSchema 不是 parameters）
# ============================================================

TOOLS = [
    {
        "name": "get_weather",
        "description": "查询指定城市的天气情况，返回温度和天气状况",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称，如北京、上海"}
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": "计算数学表达式，支持加减乘除和括号",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 (22+26)/2"}
            },
            "required": ["expression"],
        },
    },
    {
        "name": "search_knowledge",
        "description": "检索公司内部制度文档，回答考勤、年假、报销等问题",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要查询的问题"}
            },
            "required": ["query"],
        },
    },
]

TOOL_FUNCS = {
    "get_weather": get_weather,
    "calculator": calculator,
    "search_knowledge": search_knowledge,
}


# ============================================================
# 第 3 部分：JSON-RPC 请求处理（协议的核心）
# ============================================================

def handle_request(req):
    """收到一条 JSON-RPC 请求，返回一条 JSON-RPC 响应。"""
    rid = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    def ok(result):
        """所有成功结果都要带 resultType，并在 _meta 里报上服务器身份。"""
        result["_meta"] = {"io.modelcontextprotocol/serverInfo": SERVER_INFO}
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    # 方法 1：能力发现 —— 新规范取代了旧的 initialize 握手
    if method == "server/discover":
        return ok({
            "resultType": "complete",
            "protocolVersion": PROTOCOL_VERSION,
            "serverInfo": SERVER_INFO,
            "capabilities": {"tools": {"listChanged": False}},
        })

    # 方法 2：列出所有工具 —— 相当于把 agent_lab.py 的 TOOLS 发给客户端
    if method == "tools/list":
        return ok({"resultType": "complete", "tools": TOOLS})

    # 方法 3：调用工具 —— 相当于 agent_lab.py 里的 TOOL_FUNCS[name](**args)
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        func = TOOL_FUNCS.get(name)

        if func is None:
            return ok({
                "resultType": "complete",
                "isError": True,
                "content": [{"type": "text", "text": f"未知工具：{name}"}],
            })
        try:
            text = func(**arguments)
            return ok({
                "resultType": "complete",
                "content": [{"type": "text", "text": str(text)}],
            })
        except Exception as exc:
            return ok({
                "resultType": "complete",
                "isError": True,
                "content": [{"type": "text", "text": f"工具执行失败：{exc}"}],
            })

    # 未知方法：标准 JSON-RPC 错误
    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


# ============================================================
# 第 4 部分：stdio 传输循环
# ============================================================

def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            resp = handle_request(req)

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
