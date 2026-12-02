"""
hr_mcp_http_server.py —— 人事 MCP 的 Streamable HTTP 版服务端（2026-07-28 规范）

和 stdio 版的区别只有「信封」：
  - 独立进程，监听 127.0.0.1:1234，单端点 POST /mcp
  - 客户端用 Authorization: Bearer <token> 带身份
  - 工具逻辑、鉴权、审计全部复用 hr_mcp_server.py，一行不改

2026-07-28 规范的三个必需头这里都会校验：
  MCP-Protocol-Version / Mcp-Method / Mcp-Name（和方法、工具名不符 → 400）
无 session、无 initialize 握手，每个请求自带全部信息（无状态）。

用法：python hr_mcp_http_server.py    （Ctrl+C 停止）
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# 复用 stdio 版的业务层：工具、鉴权、授权、审计
from hr_mcp_server import PROTOCOL_VERSION, SERVER_INFO, handle_request, init_db

HOST = "127.0.0.1"
PORT = 1234
ENDPOINT = "/mcp"


class MCPHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # 必须显式发 Content-Length，否则连接会挂住

    def log_message(self, fmt, *args):
        print(f"[{self.address_string()}] {fmt % args}")

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, code, message):
        self._send_json(status, {
            "jsonrpc": "2.0", "id": None,
            "error": {"code": code, "message": message},
        })

    def do_GET(self):
        # 2026-07-28 已移除 GET SSE 流，单端点只走 POST
        self._error(405, -32600, "仅支持 POST /mcp（2026-07-28 已移除 GET 流）")

    def do_POST(self):
        # ① 端点检查
        if urlparse(self.path).path != ENDPOINT:
            self._error(404, -32600, f"Not found: {self.path}")
            return

        # ② 请求头检查（网络端特有的「信封」规则）
        if "application/json" not in self.headers.get("Content-Type", ""):
            self._error(415, -32600, "Content-Type 必须是 application/json")
            return
        accept = self.headers.get("Accept", "")
        if "application/json" not in accept or "text/event-stream" not in accept:
            self._error(406, -32600, "Accept 必须同时声明 application/json 和 text/event-stream")
            return

        # ③ 读 body
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw)
        except (ValueError, TypeError):
            self._error(400, -32700, "Parse error：body 不是合法 JSON")
            return

        # ④ 头与 body 必须一致（新版规范的必需头，网关靠它免解析路由）
        method = req.get("method", "")
        hdr_method = self.headers.get("Mcp-Method")
        if hdr_method and hdr_method != method:
            self._error(400, -32600, f"Mcp-Method 头({hdr_method})与 body({method})不一致")
            return
        params = req.get("params") or {}
        if method == "tools/call":
            hdr_name = self.headers.get("Mcp-Name")
            body_name = params.get("name", "")
            if hdr_name and hdr_name != body_name:
                self._error(400, -32600, f"Mcp-Name 头({hdr_name})与 body({body_name})不一致")
                return
        version = self.headers.get("MCP-Protocol-Version")
        if version and version != PROTOCOL_VERSION:
            self._error(400, -32600, f"协议版本不支持：{version}，需要 {PROTOCOL_VERSION}")
            return

        # ⑤ Origin 校验：防 DNS 重绑定攻击（恶意网页偷偷调本机服务）
        origin = self.headers.get("Origin")
        if origin and not origin.startswith(("http://127.0.0.1", "http://localhost")):
            self._error(403, -32600, f"Origin 不被允许：{origin}")
            return

        # ⑥ 关键一步：把 HTTP 头的 Bearer token 塞回 _meta，
        #    这样业务层 handle_request 完全不用改，stdio / HTTP 共用一套鉴权。
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            req.setdefault("params", {})
            req["params"].setdefault("_meta", {})["hr.ai/authToken"] = token

        # ⑦ 交给业务层处理
        resp = handle_request(req)
        status = 401 if resp.get("error", {}).get("code") == -32001 else 200
        extra = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        self._send_json(status, resp, extra)


def main():
    init_db()
    server = ThreadingHTTPServer((HOST, PORT), MCPHTTPHandler)
    print(f"MCP HTTP Server 已启动：http://{HOST}:{PORT}{ENDPOINT}")
    print(f"协议版本 {PROTOCOL_VERSION} · 服务端 {SERVER_INFO['name']} v{SERVER_INFO['version']}")
    print("按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
