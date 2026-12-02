"""
hr_agent.py —— 人事 MCP Server 的演示客户端

复用 mcp_client_ollama.py 里的 MCPClient 和协议翻译函数，
只把 SERVER_SCRIPT 换成人事服务器。这正体现了 MCP 的价值：
换一个 Server，Client 端几乎不用改。

认证演示：token 从 .env 读取，通过 MCP 协议的 _meta 传给 Server，
模型全程看不到 token。

演示五个场景：
  1. 读操作：查员工、搜部门、查工时（管理员身份）
  2. 写操作的防呆：日期格式错误、工号不存在会被拦下
  3. 写操作两阶段确认：先 confirm=false 预览，再 confirm=true 执行
  4. 让模型自己走两阶段确认流程
  5. 认证与授权：无 token / 错 token / 员工身份越权 / 工具清单裁剪

用法：python hr_agent.py
"""
import json
import os
import sqlite3

from mcp_client_ollama import MCPClient, mcp_tools_to_ollama, ollama_chat

SERVER_SCRIPT = "hr_mcp_server.py"
MODEL = "qwen2.5:7b"
SYSTEM_PROMPT = (
    "你是人事助手。查询员工信息、工时用对应工具。"
    "录入/修改工时是写操作：必须先用 confirm=false 调用一次获取摘要，"
    "把摘要展示给用户，等用户明确同意后才用 confirm=true 再次调用。"
    "绝不能跳过确认直接写入。参数不合法时如实告诉用户，不要编造。"
)


def load_env():
    """从 .env 读配置。零依赖，逻辑和服务端保持一致。"""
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


def collect_tools(client, label=""):
    """启动时列一次工具，之后复用。"""
    info = client.discover()
    print("服务器：", info["serverInfo"]["name"], "版本", info["protocolVersion"])
    tools = client.list_tools()
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}可用工具 {len(tools)} 个：", ", ".join(t["name"] for t in tools))
    return mcp_tools_to_ollama(tools)


def chat_once(client, question, ollama_tools, verbose=True):
    """跑一轮完整的 Agent 循环，返回最终答案。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for step in range(1, 8):
        resp = ollama_chat(messages, tools=ollama_tools)
        msg = resp["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content", "")
        messages.append(msg)
        for call in calls:
            fn = call["function"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if verbose:
                print(f"    -> 调用 {fn['name']}({args})")
            result = client.call_tool(fn["name"], args)
            if verbose:
                print(f"    <- {result[:120]}{'...' if len(result) > 120 else ''}")
            messages.append({"role": "tool", "content": result})
    return "达到最大步数"


def demo_auth(env):
    """场景 5：认证与授权。"""
    admin_token = env["HR_MCP_TOKEN"]
    users = json.loads(env.get("HR_TOKENS", "{}"))
    employee_token = next(
        (t for t, info in users.items() if info.get("role") == "employee"), None
    )
    if not employee_token:
        raise RuntimeError("HR_TOKENS 中没有 role=employee 的用户")

    print("=" * 70)
    print("场景 5：认证与授权")
    print("=" * 70)

    # ① 无 token：discover 公开，tools/list 被拒
    no_auth = MCPClient(SERVER_SCRIPT)
    try:
        print("[无 token] discover：", no_auth.discover()["serverInfo"]["name"], "（公开，可访问）")
        try:
            no_auth.list_tools()
        except RuntimeError as exc:
            print("[无 token] list_tools 被拒：", str(exc)[:110])
    finally:
        no_auth.close()

    # ② 错误 token
    bad = MCPClient(SERVER_SCRIPT, auth_token="this-token-is-wrong")
    try:
        try:
            bad.list_tools()
        except RuntimeError as exc:
            print("[错 token] 被拒：", str(exc)[:110])
    finally:
        bad.close()

    # ③ 员工身份：工具清单被裁剪，越权访问被拦
    emp = MCPClient(SERVER_SCRIPT, auth_token=employee_token)
    try:
        emp_tools = collect_tools(emp, label="员工张伟")
        print("[员工] 查自己 E001：", emp.call_tool("get_employee", {"employee_id": "E001"}))
        print("[员工] 查同事 E002：", emp.call_tool("get_employee", {"employee_id": "E002"}))
        print("[员工] 给同事 E002 录工时：", emp.call_tool(
            "submit_work_hours",
            {"employee_id": "E002", "work_date": "2026-12-04",
             "hours": 8, "project": "越权测试", "confirm": True},
        ))
        print("[员工] 尝试调用被裁剪的工具 search_employees：",
              emp.call_tool("search_employees", {"department": "技术部"}))
        print("[员工] 给自己录工时（预览）：", emp.call_tool(
            "submit_work_hours",
            {"employee_id": "E001", "work_date": "2026-12-04",
             "hours": 2, "project": "学习 MCP", "confirm": False},
        ))

        # ④ 让模型在裁剪后的工具清单下工作
        print("\n[员工] 让模型尝试查同事 E002（工具清单里只有 3 个）：")
        print("答案：", chat_once(emp, "查一下员工 E002 的信息", emp_tools))
    finally:
        emp.close()

    # ⑤ 审计日志：看操作者是否记录正确
    db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hr_demo.db")
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT ts, action, actor FROM audit_log ORDER BY id DESC LIMIT 6"
    ).fetchall()
    conn.close()
    print("\n最近 6 条审计日志（时间｜操作｜操作者）：")
    for row in rows:
        print("  ", " | ".join(str(x) for x in row))


def demo():
    env = load_env()
    token = env.get("HR_MCP_TOKEN")
    if not token:
        raise RuntimeError(".env 里缺少 HR_MCP_TOKEN")

    client = MCPClient(SERVER_SCRIPT, auth_token=token)
    try:
        ollama_tools = collect_tools(client, label="管理员陈主管")
        print()

        # 场景 1：读操作
        print("=" * 70)
        print("场景 1：读操作（无副作用，直接查）")
        print("=" * 70)
        for q in [
            "查一下员工 E001 的信息",
            "技术部现在有哪些在职员工？",
            "E001 在 2026-12-01 到 2026-12-02 的工时是多少？",
        ]:
            print("问题：", q)
            print("答案：", chat_once(client, q, ollama_tools))
            print()

        # 场景 2：写操作防呆 —— 直接调用，看校验拦不拦
        print("=" * 70)
        print("场景 2：写操作防呆（故意传错参数）")
        print("=" * 70)
        print("错误日期：", client.call_tool(
            "submit_work_hours",
            {"employee_id": "E001", "work_date": "12/03/2026",
             "hours": 8, "project": "测试"},
        ))
        print("错误工号：", client.call_tool(
            "submit_work_hours",
            {"employee_id": "E999", "work_date": "2026-12-03",
             "hours": 8, "project": "测试"},
        ))
        print("超时工时：", client.call_tool(
            "submit_work_hours",
            {"employee_id": "E001", "work_date": "2026-12-03",
             "hours": 30, "project": "测试"},
        ))
        print()

        # 场景 3：两阶段确认
        print("=" * 70)
        print("场景 3：写操作两阶段确认")
        print("=" * 70)
        args = {"employee_id": "E001", "work_date": "2026-12-03",
                "hours": 6.0, "project": "MCP 项目", "note": "写讲义"}
        print("第一步 confirm=false：")
        print(client.call_tool("submit_work_hours", {**args, "confirm": False}))
        print()
        print("第二步 confirm=true（用户已确认）：")
        print(client.call_tool("submit_work_hours", {**args, "confirm": True}))
        print()
        print("再查一次，确认真的写进去了：")
        print(client.call_tool("get_work_hours", {"employee_id": "E001"}))
        print()

        # 场景 4：让模型自己走两阶段流程
        print("=" * 70)
        print("场景 4：让模型自己处理确认流程")
        print("=" * 70)
        q = "帮 E002 录入 2026-12-03 的 8 小时工时，项目是官网改版。先给我摘要，我确认后再写。"
        print("问题：", q)
        print("答案：", chat_once(client, q, ollama_tools))
        print()

        # 场景 5：认证与授权
        demo_auth(env)

    finally:
        client.close()


if __name__ == "__main__":
    demo()
