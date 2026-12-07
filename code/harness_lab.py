"""
阶段 10 · 最小可用 Harness
============================================================
把前两周学的三个零件拼成一个骨架：
  · agent_lab.py        —— 决策循环（Model + tools 的来回）
  · mcp_client_ollama.py —— 能力层（MCP 协议调工具）
  · skill_lab.py        —— 知识层（SKILL.md 三层渐进式披露）

Harness = 围绕模型那层「怎么跑」的代码：路由 → 决策 → 执行 → 回灌 → 再判断，
外加终止判断和轨迹日志。模型只负责「想」，骨架负责「跑」。

运行：python harness_lab.py
前提：Ollama 在跑（qwen2.5:7b）、工作目录有 skills/ 和 hr_mcp_server.py
"""

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# 中文 Windows 终端统一 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent

def _find_path(name, is_dir=False):
    """兼容根目录和 code/ 两种布局：脚本同级 → 父级 → cwd → cwd 父级。"""
    candidates = [
        BASE_DIR / name,
        BASE_DIR.parent / name,
        Path.cwd() / name,
        Path.cwd().parent / name,
    ]
    for p in candidates:
        if (p.is_dir() if is_dir else p.is_file()):
            return p
    return candidates[0]

SKILLS_DIR = _find_path("skills", is_dir=True)
SERVER_SCRIPT = _find_path("hr_mcp_server.py")
ENV_FILE = _find_path(".env")

# 复用现成零件（两者都有 if __name__ 保护，import 安全）
from mcp_client_ollama import MCPClient, mcp_tools_to_ollama, ollama_chat
from skill_lab import SkillRegistry

MODEL = "qwen2.5:7b"


# ============================================================
# 第 1 部分：轨迹日志 —— Harness 的「行车记录仪」
# ============================================================

class Trace:
    """每一步决策记一行结构化日志。出问题时能回答「它当时为什么这么做」。"""

    def __init__(self, task):
        self.task = task
        self.start = time.time()
        self.events = []

    def log(self, event, **fields):
        rec = {
            "seq": len(self.events) + 1,
            "t": round(time.time() - self.start, 3),  # 相对秒，方便看耗时
            "event": event,
            **fields,
        }
        self.events.append(rec)
        line = f"  [trace {rec['seq']:02d} | +{rec['t']:5.2f}s] {event}"
        if fields:
            line += "  " + " ".join(f"{k}={v!r}" for k, v in fields.items())
        print(line)

    def summary(self):
        return {
            "task": self.task,
            "elapsed_s": round(time.time() - self.start, 2),
            "steps": len(self.events),
            "events": self.events,
        }


# ============================================================
# 第 2 部分：技能路由层 —— 第一层元数据常驻，选中才加载正文
# ============================================================

ROUTER_SYSTEM = (
    "你是技能路由器。根据用户问题，从下面的技能清单里选出最该使用的一个。\n"
    "只输出技能名称一个词，不要解释、不要标点。如果没有合适的技能，输出 NONE。\n\n"
)

def route_skill(question, registry, trace):
    """只看目录（元数据）做路由，正文此时还没进上下文——这是渐进式披露的关键。"""
    catalog = registry.catalog_text()
    system = ROUTER_SYSTEM + catalog
    resp = ollama_chat([
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ])
    answer = resp["message"].get("content", "").strip()
    names = [s["name"] for s in registry.catalog()] + ["NONE"]
    # 模型可能输出「技能名：xxx」或带解释，取第一个能匹配的合法名字
    for name in sorted(names, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", answer, re.I):
            trace.log("route", reply=answer, chosen=name,
                      catalog_chars=len(catalog))
            return name
    trace.log("route", reply=answer, chosen="NONE", catalog_chars=len(catalog))
    return "NONE"


# ============================================================
# 第 3 部分：统一 Harness 主循环
# ============================================================

BASE_SYSTEM = (
    "你是一个得力助手。需要实时数据、精确计算或查资料时，必须调用提供的工具，"
    "不要凭记忆编造。工具返回的结果是可信事实，基于它给出简洁回答。"
)

def run_harness(question, registry, client, ollama_tools,
                max_steps=6, timeout_s=180, trace=None):
    """
    完整的一次任务执行：
      ① 路由选技能 → ② 加载技能正文 → ③ 模型决策 → ④ MCP 执行 → ⑤ 回灌 → 回到 ③
    终止条件：模型不再调工具 / 达到 max_steps / 超时 / 重复调用同一工具（防死循环）
    """
    trace = trace or Trace(question)
    deadline = time.time() + timeout_s

    # ① 技能路由：只把元数据目录给模型
    skill = route_skill(question, registry, trace)

    # ② 选中才加载正文（第二层），这是「知识」进入上下文的入口
    system = BASE_SYSTEM
    if skill != "NONE":
        body = registry.load_body(skill)
        system += f"\n\n## 本任务必须遵守的操作规程（来自技能 {skill}）\n{body}"
        trace.log("skill_loaded", skill=skill, body_chars=len(body))

        # 第三层：正文提到 references/ 且问题涉及录入/校验时，按需加载细则
        if "references/" in body and re.search(r"录入|工时|校验|提交", question):
            ref = re.search(r"`(references/[^`]+)`", body)
            if ref:
                rules = registry.load_resource(skill, ref.group(1))
                system += f"\n\n## 按需加载的细则（{ref.group(1)}）\n{rules}"
                trace.log("resource_loaded", path=ref.group(1),
                          chars=len(rules))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

    last_signature = None
    repeat_count = 0

    for step in range(1, max_steps + 1):
        # 终止条件 1：超时
        if time.time() > deadline:
            trace.log("stop", reason="timeout")
            return "⏱ 超时，已停止。", trace

        # ③ 模型决策：带着工具清单（能力层）和技能正文（知识层）去想
        resp = ollama_chat(messages, tools=ollama_tools)
        msg = resp["message"]
        calls = msg.get("tool_calls") or []

        # 终止条件 2：模型不再调工具 —— 正常结束
        if not calls:
            trace.log("final", step=step, answer=(msg.get("content") or "")[:160])
            return msg.get("content", ""), trace

        trace.log("decide", step=step, tool_calls=[c["function"]["name"] for c in calls])
        messages.append(msg)

        for call in calls:
            func = call["function"]
            name = func["name"]
            args = func.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)

            # 终止条件 3：重复调用同一工具+同一参数 —— 防死循环
            signature = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if signature == last_signature:
                repeat_count += 1
            else:
                repeat_count = 0
                last_signature = signature
            if repeat_count >= 2:
                trace.log("stop", reason="repeated_call", tool=name,
                          note="连续 3 次相同调用，判定为死循环")
                return "⚠ 检测到重复调用，已主动终止。", trace

            # ④ 通过 MCP 执行（不是直接调本地函数）
            result = client.call_tool(name, args)
            trace.log("tool_result", tool=name, args=args,
                      result=result[:120].replace("\n", " "))

            # ⑤ 结果回灌，让模型进入下一轮判断
            messages.append({"role": "tool", "content": result})

    # 终止条件 4：达到最大步数
    trace.log("stop", reason="max_steps", limit=max_steps)
    return "已达最大步数，仍未得到最终答案。", trace


# ============================================================
# 第 4 部分：练习入口
# ============================================================

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def load_token():
    """从 .env 读管理员 token（教学假值）"""
    if not ENV_FILE.is_file():
        return "hr-admin-7f3a9c2e"
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("HR_MCP_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "hr-admin-7f3a9c2e"


def main():
    section("阶段 10 · 最小可用 Harness：Skill + MCP 合体")
    print(f"模型: {MODEL}")
    print(f"技能目录: {SKILLS_DIR}")
    print(f"MCP Server: {SERVER_SCRIPT}")

    registry = SkillRegistry(SKILLS_DIR)
    client = MCPClient(str(SERVER_SCRIPT), auth_token=load_token())

    try:
        discover = client.discover()
        mcp_tools = client.list_tools()
        ollama_tools = mcp_tools_to_ollama(mcp_tools)
        section("零件清单")
        print(f"Server: {discover['serverInfo']['name']} v{discover['serverInfo']['version']}")
        print(f"技能（第一层元数据）: {[s['name'] for s in registry.catalog()]}")
        print(f"MCP 工具（能力层）: {[t['name'] for t in mcp_tools]}")

        # --- 练习 1：端到端综合任务（ Skill + MCP 合体 ）---
        section("练习 1：端到端 —— 技能路由 + 查员工 + 脱敏")
        q1 = "查一下员工 E001 的信息，告诉我姓名、部门和联系方式"
        answer1, trace1 = run_harness(q1, registry, client, ollama_tools, max_steps=5)
        print("\n最终回答:\n" + answer1)
        print("\n轨迹汇总:", json.dumps(trace1.summary(), ensure_ascii=False)[:900])

        # --- 练习 2：写操作必须两阶段 ---
        section("练习 2：写操作 —— 技能规则逼出「先预览后确认」")
        q2 = "帮员工 E002 录入 2026-12-05 的 8 小时工时，项目是 CRM 重构。先给我摘要，别直接提交"
        answer2, trace2 = run_harness(q2, registry, client, ollama_tools, max_steps=5)
        print("\n最终回答:\n" + answer2)
        print("\n轨迹汇总:", json.dumps(trace2.summary(), ensure_ascii=False)[:1200])

        # --- 练习 3：无关问题，路由输出 NONE ---
        section("练习 3：无关问题 —— 路由 NONE，不加载技能、不调工具")
        q3 = "今天天气怎么样？我只是随便问问"
        answer3, trace3 = run_harness(q3, registry, client, ollama_tools, max_steps=3)
        print("\n最终回答:\n" + answer3)
        print("\n轨迹汇总:", json.dumps(trace3.summary(), ensure_ascii=False)[:700])

        # --- 练习 4：防死循环演示（人为把上限压到 1 步）---
        section("练习 4：终止判断 —— max_steps 兜底（人为设为 1 步）")
        q4 = "查员工 E001 的工时，再查一次，反复查 10 次"
        answer4, trace4 = run_harness(q4, registry, client, ollama_tools, max_steps=1)
        print("\n最终回答:\n" + answer4)
        print("\n轨迹汇总:", json.dumps(trace4.summary(), ensure_ascii=False)[:700])

        section("完成")
        print("统一 Harness = Model(想) + Skill(会什么) + MCP(用什么工具) + 骨架(怎么跑)")
        print("骨架新增的三样东西：技能路由、终止判断、轨迹日志 —— 这就是 Agent 与脚本的分界。")

    finally:
        client.close()


if __name__ == "__main__":
    main()
