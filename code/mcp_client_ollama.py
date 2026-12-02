"""
mcp_client_ollama.py —— 手写 MCP Client + qwen2.5:7b 当决策大脑

这个文件把两样东西接起来：
  1. 左边：MCP 协议（启动 server 子进程，stdio 交换 JSON-RPC）
  2. 右边：Ollama 的 function calling（昨天 agent_lab.py 已经验证过能跑）

数据流：
  用户问题 -> qwen2.5 决定调哪个工具（Ollama 格式 tool_calls）
          -> Client 翻译成 MCP 的 tools/call 请求
          -> Server 执行工具，返回结果
          -> Client 翻译回 Ollama 的 role=tool 消息，喂给模型
          -> 模型给出最终答案

用法：python mcp_client_ollama.py
前置：Ollama 服务在跑，qwen2.5:7b 已安装
"""
import json
import os
import subprocess
import sys
import urllib.request

SERVER_SCRIPT = "mcp_server_minimal.py"
MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434"
PROTOCOL_VERSION = "2026-07-28"
CLIENT_INFO = {"name": "ollama-mcp-lab", "version": "1.0.0"}


# ============================================================
# 第 1 部分：MCP Client —— 管理子进程 + 收发 JSON-RPC
# ============================================================

class MCPClient:
    def __init__(self, script_path, auth_token=None):
        # auth_token 放在协议 _meta 里传给 Server，不进工具参数、不进模型上下文
        self.auth_token = auth_token
        # 把 server 作为本地子进程启动，用 stdio 通信
        # 关键：强制子进程也用 UTF-8 输出。中文 Windows 默认用 GBK，
        # 而下面 readline 按 utf-8 解码，两边不一致会导致 UnicodeDecodeError。
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        self.proc = subprocess.Popen(
            [sys.executable, script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self.msg_id = 0

    def _send(self, method, params=None):
        """发一条 JSON-RPC 请求，读一条响应。"""
        self.msg_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self.msg_id,
            "method": method,
            "params": params or {},
        }
        # 2026-07-28 规范：每个请求都自带版本和客户端信息，无需握手
        request["params"]["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        # 认证信息只走协议层：模型看不到，工具参数里也不会出现
        if self.auth_token:
            request["params"]["_meta"]["hr.ai/authToken"] = self.auth_token

        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Server 无响应，可能崩了：{err}")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"MCP 错误：{response['error']}")
        return response["result"]

    def discover(self):
        """问服务器支持什么（对应服务端的 server/discover）。"""
        return self._send("server/discover")

    def list_tools(self):
        """列出工具（对应服务端的 tools/list）。"""
        return self._send("tools/list")["tools"]

    def call_tool(self, name, arguments):
        """调用工具（对应服务端的 tools/call）。"""
        result = self._send("tools/call", {"name": name, "arguments": arguments})
        # MCP 的结果是 content 数组，这里把文本拼成一个字符串
        texts = [item.get("text", "") for item in result.get("content", [])
                 if item.get("type") == "text"]
        return "\n".join(texts)

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=5)


# ============================================================
# 第 2 部分：Ollama 侧 —— 复用昨天 agent_lab.py 的思路
# ============================================================

def ollama_chat(messages, tools=None):
    payload = {"model": MODEL, "messages": messages, "stream": False}
    if tools is not None:
        payload["tools"] = tools
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def mcp_tools_to_ollama(mcp_tools):
    """
    关键的一步翻译：
      MCP 的工具字段叫 inputSchema
      Ollama 的叫 function.parameters
    结构几乎一样，改个名字就能喂给模型。
    """
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in mcp_tools
    ]


SYSTEM_PROMPT = (
    "你是一个得力助手。遇到需要实时数据、精确计算或查资料的问题时，"
    "必须调用提供的工具来获取信息，不要凭记忆编造。"
    "工具返回的结果是可信的事实，请基于它给出简洁回答。"
)


# ============================================================
# 第 3 部分：把两边接起来 —— 完整的 MCP Agent 循环
# ============================================================

def run_agent(client, question, ollama_tools, max_steps=6, verbose=True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        resp = ollama_chat(messages, tools=ollama_tools)
        msg = resp["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            if verbose:
                print(f"  [第 {step} 轮] 模型给出最终答案")
            return msg.get("content", "")

        if verbose:
            print(f"  [第 {step} 轮] 模型请求调用 {len(tool_calls)} 个工具")

        messages.append(msg)

        for call in tool_calls:
            func = call["function"]
            name = func["name"]
            args = func.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)

            if verbose:
                print(f"        -> 通过 MCP 调用 {name}({args})")

            # 这就是 MCP 与昨天手写版的核心差别：
            # 不再直接调本地函数，而是发一条 tools/call 协议消息
            result = client.call_tool(name, args)

            if verbose:
                print(f"        <- MCP 返回：{result}")

            messages.append({"role": "tool", "content": result})

    return "达到最大步数，仍未得到最终答案"


# ============================================================
# 练习入口
# ============================================================

def main():
    print("\nMCP Client + Ollama 实验\n")

    client = MCPClient(SERVER_SCRIPT)
    try:
        # 练习 1：看协议层发生了什么
        print("=" * 70)
        print("练习 1：server/discover —— 服务器自我介绍")
        print("=" * 70)
        info = client.discover()
        print(json.dumps(info, ensure_ascii=False, indent=2))
        print()

        print("=" * 70)
        print("练习 2：tools/list —— 模型能看到的工具清单")
        print("=" * 70)
        mcp_tools = client.list_tools()
        print(json.dumps(mcp_tools, ensure_ascii=False, indent=2))
        print()
        print("注意字段名：MCP 用 inputSchema，Ollama 要 parameters")
        print()

        # 练习 3：手动发一次 tools/call，绕开模型，直接看协议
        print("=" * 70)
        print("练习 3：tools/call —— 手动调用 calculator")
        print("=" * 70)
        result = client.call_tool("calculator", {"expression": "(135 + 27) * 4"})
        print("返回结果：", result)
        print()

        # 练习 4：把模型接进来，跑完整链路
        print("=" * 70)
        print("练习 4：qwen2.5 通过 MCP 协议调用工具")
        print("=" * 70)
        ollama_tools = mcp_tools_to_ollama(mcp_tools)
        questions = [
            "北京今天天气怎么样？",
            "(135 + 27) * 4 等于多少？",
            "公司核心工作时间是几点？",
            "北京和上海哪个城市更热？两地气温相差多少度？",
        ]
        for q in questions:
            print("问题：", q)
            answer = run_agent(client, q, ollama_tools)
            print("答案：", answer)
            print()

    finally:
        client.close()


if __name__ == "__main__":
    main()
