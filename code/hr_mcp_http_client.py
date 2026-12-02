"""
hr_mcp_http_client.py —— 人事 MCP 的 HTTP 客户端（独立进程，无需启动子进程）

对比 stdio 版：
  - stdio：MCPClient 用 subprocess.Popen 把 Server 拉起来，走 stdin/stdout 管道
  - HTTP ：Server 独立跑在 127.0.0.1:1234，Client 只发 HTTP POST

但两个版本给上层看到的接口一样（discover / list_tools / call_tool），
所以 Agent 编排代码几乎不用动 —— 这就是「传输层可替换」的实际含义。

用法：
  1. 先启动服务端：python hr_mcp_http_server.py
  2. 再运行客户端：python hr_mcp_http_client.py
  3. 想连模型跑一轮：python hr_mcp_http_client.py --agent
"""
import json
import os
import sys
import urllib.error
import urllib.request

from mcp_client_ollama import PROTOCOL_VERSION, CLIENT_INFO, mcp_tools_to_ollama, ollama_chat

BASE_URL = "http://127.0.0.1:1234/mcp"
_msg_id = 0


def load_env():
    """从 .env 读 token，零依赖。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(3):
        path = os.path.join(here, ".env")
        if os.path.exists(path):
            data = {}
            with open(path, encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        data[k.strip()] = v.strip().strip('"').strip("'")
            return data
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    raise RuntimeError("找不到 .env，请复制 .env.example 为 .env")


def parse_sse(raw):
    """
    服务端有权返回 application/json 或 text/event-stream。
    这里演示怎么从 SSE 里取最后一条完整响应（规范要求客户端两种都支持）。
    """
    last = None
    for line in raw.splitlines():
        if line.startswith("data:"):
            last = json.loads(line[5:].strip())
    if last is None:
        raise RuntimeError("SSE 流里没有 data 事件")
    return last


class HTTPClient:
    """和 MCPClient 同接口，只是把「写管道/读管道」换成「HTTP POST」。"""

    def __init__(self, base_url=BASE_URL, token=None):
        self.base_url = base_url
        self.token = token

    def _send(self, method, params=None):
        global _msg_id
        _msg_id += 1
        params = dict(params or {})
        request = {
            "jsonrpc": "2.0",
            "id": _msg_id,
            "method": method,
            "params": params,
        }
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
        }

        # HTTP 端特有的「信封」：版本、方法名、工具名都镜像到请求头
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Mcp-Method": method,
        }
        if method == "tools/call":
            headers["Mcp-Name"] = params.get("name", "")
        # token 走 HTTP 标准认证头，不进 JSON-RPC body，模型更看不到
        if self.token:
            headers["Authorization"] = "Bearer " + self.token

        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                content_type = resp.headers.get("Content-Type", "")
                raw = resp.read().decode("utf-8")
                payload = (parse_sse(raw) if "text/event-stream" in content_type
                           else json.loads(raw))
        except urllib.error.HTTPError as exc:
            # 401 / 400 也带 JSON body，读出来让调用方看到具体原因
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                raise RuntimeError(f"HTTP {exc.code}: {raw[:200]}") from exc

        if "error" in payload:
            raise RuntimeError(f"MCP 错误（HTTP）：{payload['error']}")
        return payload["result"]

    def discover(self):
        return self._send("server/discover")

    def list_tools(self):
        return self._send("tools/list")["tools"]

    def call_tool(self, name, arguments):
        result = self._send("tools/call", {"name": name, "arguments": arguments})
        texts = [item.get("text", "") for item in result.get("content", [])
                 if item.get("type") == "text"]
        return "\n".join(texts)

    def close(self):
        pass   # 网络端没有子进程可杀，这正是和无状态版最大的区别之一


def agent_loop(client, question, ollama_tools):
    """模型编排层和 stdio 版几乎一模一样，只换 client 对象。"""
    messages = [
        {"role": "system", "content": "你是人事助手。用工具回答问题，越权时如实告诉用户。"},
        {"role": "user", "content": question},
    ]
    for _ in range(6):
        msg = ollama_chat(messages, tools=ollama_tools)["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content", "")
        messages.append(msg)
        for call in calls:
            fn = call["function"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            print(f"    -> HTTP 请求 {fn['name']}({args})")
            result = client.call_tool(fn["name"], args)
            print(f"    <- {result[:100]}")
            messages.append({"role": "tool", "content": result})
    return "达到最大步数"


def main():
    env = load_env()
    admin_token = env.get("HR_MCP_TOKEN")
    users = json.loads(env.get("HR_TOKENS", "{}"))
    emp_token = next((t for t, i in users.items() if i.get("role") == "employee"), None)

    print("=" * 70)
    print("HTTP 版 MCP 演示 —— 服务端独立运行在 127.0.0.1:1234")
    print("=" * 70)
    try:
        probe = HTTPClient().discover()
        print("服务可达：", probe["serverInfo"], "协议", probe["protocolVersion"])
    except Exception as exc:
        print(f"\n连不上服务端：{exc}")
        print("请先在另一个终端运行：python hr_mcp_http_server.py")
        sys.exit(1)

    print("\n[1] 无 token 请求")
    try:
        HTTPClient().list_tools()
    except RuntimeError as exc:
        print("   ", str(exc)[:130])

    print("\n[2] 错误 token")
    try:
        HTTPClient(token="wrong-token").list_tools()
    except RuntimeError as exc:
        print("   ", str(exc)[:130])

    print("\n[3] 管理员身份")
    admin = HTTPClient(token=admin_token)
    tools = admin.list_tools()
    print("    可用工具：", [t["name"] for t in tools])
    print("    查 E001：", admin.call_tool("get_employee", {"employee_id": "E001"}))

    print("\n[4] 员工身份")
    emp = HTTPClient(token=emp_token)
    emp_tools = emp.list_tools()
    print("    可用工具：", [t["name"] for t in emp_tools])
    print("    查自己：", emp.call_tool("get_employee", {"employee_id": "E001"}))
    print("    查同事：", emp.call_tool("get_employee", {"employee_id": "E002"}))

    if "--agent" in sys.argv:
        print("\n[5] 本地模型经 HTTP 协议调用工具")
        ollama_tools = mcp_tools_to_ollama(tools)
        print("    问题：技术部现在有哪些在职员工？")
        print("    答案：", agent_loop(admin, "技术部现在有哪些在职员工？", ollama_tools))
        print("\n[6] 员工身份下让模型查同事")
        print("    问题：查一下 E002 的信息")
        print("    答案：", agent_loop(emp, "查一下 E002 的信息",
                                  mcp_tools_to_ollama(emp_tools)))

    print("\n完成。stdio 版和 HTTP 版用的是同一套 handle_request 业务代码。")


if __name__ == "__main__":
    main()
