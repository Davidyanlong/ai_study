"""
阶段 13 · 规划、反思与多 Agent —— 给 Harness 装上「决策能力」

阶段 10-12 装齐了骨架和记忆，但决策是「模型想到哪算哪」。
这里加三层决策能力：先规划再执行、做完会反思、复杂任务能分工。

五个练习（覆盖大纲 13.1-13.6）：
  1 Plan-and-Execute：先出子任务队列，逐步执行，失败触发重规划
  2 Reflexion：做完自我批判，2 轮精炼
  3 反思的代价：量化成功率与推理次数，判断「什么任务值得反思」
  4 多 Agent：Supervisor 派活 + 共享黑板 + 结果摘要化
  5 反模式：单 Agent vs 多 Agent 的 token 对比，先单后多

运行：python plan_lab.py
前提：Ollama 在跑，有 qwen2.5:7b。零第三方依赖，纯标准库。
"""

import json
import os
import re
import time
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("PLAN_CHAT_MODEL", "qwen2.5:7b")
CHAT_URL = OLLAMA_URL + "/api/chat"
GEN_URL = OLLAMA_URL + "/api/generate"


# ============================================================
# 基础设施：对话、计数、JSON 解析、日志
# ============================================================

def _post(url, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def chat(prompt, system=None, num_predict=300, temperature=0.2):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    data = _post(CHAT_URL, {
        "model": CHAT_MODEL, "messages": msgs, "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    })
    return data["message"]["content"].strip()


def count_tokens(text):
    """用 /api/generate 生成 1 token 换精确输入 token 数（阶段 9/12 的技巧）。"""
    data = _post(GEN_URL, {
        "model": CHAT_MODEL, "prompt": text, "stream": False,
        "options": {"num_predict": 1},
    })
    return data.get("prompt_eval_count", 0)


def parse_json(text):
    """小模型常把 JSON 裹在 ```json 里或带解释，先剥壳再解析。"""
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1)
    start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
    if start < 0:
        return None
    end = max(text.rfind("]"), text.rfind("}"))
    if end < start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def section(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


class Trace:
    """跟 harness_lab.py 同款的行车记录仪，这里轻量版。"""

    def __init__(self, task):
        self.task = task
        self.events = []

    def log(self, event, **fields):
        rec = {"seq": len(self.events) + 1, "event": event, **fields}
        self.events.append(rec)
        line = f"  [{rec['seq']:02d}] {event}"
        if fields:
            line += "  " + " ".join(f"{k}={v!r}" for k, v in fields.items())
        print(line)


# ============================================================
# 模拟工具：真实 Python 函数，规划用模型、执行用代码
# ============================================================

def _extract_num(x):
    """从上一步结果文字里抠出数字，模拟 Harness 做变量绑定。"""
    m = re.search(r"(\d+)", str(x))
    return int(m.group(1)) if m else 0


TOOLS = {
    "lookup_hotel": lambda city: f"{city}酒店均价 520 元/晚",
    "lookup_flight": lambda city: f"{city}往返机票 980 元",
    "estimate_flight": lambda city: f"{city}机票估算 1000 元（数据源降级）",
    "compute": lambda a, b: f"合计 {_extract_num(a) + _extract_num(b)} 元",
}

TOOL_DESC = "\n".join(f"- {k}: {v}" for k, v in [
    ("lookup_hotel(city)", "查酒店价，优先用"),
    ("lookup_flight(city)", "查机票价，优先用主数据源"),
    ("estimate_flight(city)", "机票降级估算，仅当 lookup_flight 失败时用"),
    ("compute(a, b)", "把前两步的金额相加"),
])


# ============================================================
# 练习 1 · Plan-and-Execute：先规划，失败重规划
# ============================================================

PLAN_SYSTEM = (
    "你是任务规划器。把任务拆成有序子任务，输出 JSON 数组，每项含 id、tool、args。\n"
    "只输出 JSON，不要解释。可用工具：\n" + TOOL_DESC
)


def make_plan(task, trace, failed=None):
    hint = ""
    if failed:
        hint = (f"\n注意：上一步 {failed} 失败（数据源不可用），"
                "请改用可用的兜底工具重新规划剩余步骤。")
    reply = chat(task + hint, system=PLAN_SYSTEM, num_predict=250)
    plan = parse_json(reply)
    if not isinstance(plan, list):
        # 小模型 JSON 不稳是常态，教学演示用兜底计划继续，讲义会讲生产解法
        plan = [
            {"id": 1, "tool": "lookup_hotel", "args": ["北京"]},
            {"id": 2, "tool": "estimate_flight" if failed else "lookup_flight",
             "args": ["北京"]},
        ]
        trace.log("plan_fallback", reason="json_parse_failed")
    else:
        trace.log("plan", steps=len(plan))
    return plan


def run_step(step, trace):
    tool = step.get("tool")
    args = step.get("args", [])
    trace.log("execute", tool=tool, args=args)
    if tool not in TOOLS:
        return None, f"未知工具 {tool}"
    try:
        if tool == "lookup_flight" and "北京" in str(args):
            # 故意让北京机票数据源失败，触发重规划
            trace.log("tool_error", tool=tool, reason="数据源不可用")
            return None, "数据源不可用"
        return TOOLS[tool](*args), None
    except Exception as e:
        return None, str(e)


def demo_plan_execute():
    section("练习 1 · Plan-and-Execute：先规划再执行，失败触发重规划")
    trace = Trace("安排北京差旅预算")
    task = "查北京酒店均价和往返机票价，算合计。先列计划，再逐步执行。"

    plan = make_plan(task, trace)
    results = {}       # tool 名 → 结果文字
    by_id = {}         # 步骤 id → 结果文字（模型常写「引用第 N 步」）

    def bind(args):
        out = []
        for a in args:
            if isinstance(a, str):
                key = a.split("(")[0]         # "lookup_hotel(city)的结果" → lookup_hotel
                out.append(results.get(key, a))
            elif isinstance(a, int) and a in by_id:   # args=[1,2] 指第 1、2 步
                out.append(by_id[a])
            else:
                out.append(a)
        return out

    for step in plan:
        tool = step.get("tool")
        step = {**step, "args": bind(step.get("args", []))}
        out, err = run_step(step, trace)
        step_id = step.get("id")
        if step_id is not None:
            by_id[step_id] = out
        if err:
            # 失败 → 带着失败上下文重新规划，而不是整条链崩掉
            trace.log("replan_triggered", because=err)
            plan2 = make_plan(task, trace, failed=tool)
            for step2 in plan2:
                out2, err2 = run_step({**step2, "args": bind(step2.get("args", []))}, trace)
                if not err2:
                    results[step2.get("tool")] = out2
                    if step2.get("id") is not None:
                        by_id[step2["id"]] = out2
            break
        results[tool] = out

    print("\n  执行结果：")
    for r in results.values():
        print("   -", r)
    print("\n  要点：规划与执行分离。规划一次、执行多次；某步失败只重规划剩余步骤，")
    print("        不必从头再来。模型规划里的『引用上一步』要由代码做变量绑定，")
    print("        不能指望模型把中间数值直接填对——这也体现了 Harness 的价值。")


# ============================================================
# 练习 2 · Reflexion：做完自我批判，2 轮精炼
# ============================================================

CRITIC_SYSTEM = (
    "你是严苛的审稿人。只指出一个问题：最影响读者理解的那一点。\n"
    "一句话输出，不要客套，不要提优点。"
)


def demo_reflexion():
    section("练习 2 · Reflexion：做完自我批判，2 轮精炼")
    question = "用通俗的话向非技术的老板解释什么是 RAG，100 字以内。"
    drafts = []
    prompt = question
    for round_no in range(1, 3):
        draft = chat(prompt, num_predict=200)
        drafts.append(draft)
        print(f"\n  第 {round_no} 稿（{len(draft)} 字）：{draft[:120]}")
        if round_no == 2:
            break
        critique = chat(f"下面是回答：\n{draft}\n\n请指出一个问题。",
                        system=CRITIC_SYSTEM, num_predict=80)
        print(f"  审稿意见：{critique}")
        prompt = (f"{question}\n\n上一稿：{draft}\n审稿意见：{critique}\n"
                  "请针对意见改进，重写一版。只输出新回答，不要解释。")

    print("\n  要点：Reflexion = 执行 → 批判 → 带着批判重试。")
    print("        第 2 稿不是模型「突然想通」，是 Harness 把批判意见塞回了上下文。")
    print("        跟阶段 12 的记忆 Injection 是同一招，只是批判意见现写现用。")


# ============================================================
# 练习 3 · 反思的代价：量化成本，判断值不值
# ============================================================

def demo_reflection_cost():
    section("练习 3 · 反思的代价：一个真实的 7B 能力边界")
    task = "17 乘以 23，再减 100，等于多少？"

    def correct(text):
        return "291" in text

    # ① 心算直答：7B 模型在多步算术上常翻车
    direct = chat(task + " 只输出最终数字，不要过程。", num_predict=20)

    # ② 写过程（Reflexion 的本质：把推理步骤显式化），token 给足别截断
    stepwise = chat("请一步步计算：17×23，再减 100。"
                    "每一步都写出算式，最后单独一行输出「答案：<数字>」。",
                    num_predict=400)
    if not correct(stepwise):
        # 第一次没给出答案就带着失败重试一次——这才是 Reflexion 的「反思后重试」
        stepwise = chat("你上次的回答没有给出最终数字。请重新算一遍，"
                        "最后单独一行输出「答案：<数字>」。", num_predict=200)

    tok_direct = count_tokens(task + " " + direct)
    tok_step = count_tokens(task + " " + stepwise)
    print(f"  心算直答    : {'✅ 对' if correct(direct) else '❌ 错'}  "
          f"1 次调用 / 约 {tok_direct} tokens → {direct[:30]}")
    print(f"  写过程+重试 : {'✅ 对' if correct(stepwise) else '❌ 错'}  "
          f"约 {tok_step} tokens → ...{stepwise[-40:]}")
    print(f"  token 成本 ×{tok_step / max(tok_direct, 1):.1f}"
          f"（写过程输出更长，所以更贵）")

    # 判定按实测给，不硬编码「写过程一定对」
    if correct(stepwise) and not correct(direct):
        print("\n  ✅ 本次实测：心算错、写过程对。7B 的能力没变，只是把隐式直觉换成显式步骤——")
        print("     这正是 Reflexion / CoT 的收益来源。")
    elif correct(stepwise) and correct(direct):
        print("\n  本次实测：两次都对（这题对模型太简单，换更难的乘法更容易看出差别）。")
    else:
        print("\n  ⚠️ 本次实测：连写过程也没算对——7B 的多步算术确实不稳，别指望它心算。")

    print("\n  要点：反思不是免费的，也不是万能的。它把推理步骤显式化，")
    print("        对多步推理有效，对简单问答是浪费。而且能写过程 ≠ 算得准——")
    print("        精确计算该交给代码工具（练习 1 的 compute），别指望模型心算。")


# ============================================================
# 练习 4 · 多 Agent：Supervisor 派活 + 共享黑板 + 摘要化
# ============================================================

def demo_multi_agent():
    section("练习 4 · 多 Agent：主管派活，专家各干，黑板汇总")
    blackboard = {}
    product = "一款面向学生的离线 AI 笔记软件"

    specs = [
        ("技术专家", "列出 3 个技术特性，每个不超过 12 字。", "tech"),
        ("营销专家", "写 3 个打动学生的卖点，每个不超过 12 字。", "market"),
    ]
    for role, instruction, key in specs:
        out = chat(instruction + f"\n产品：{product}",
                   system=f"你是{role}，只输出要点，每行一条。",
                   num_predict=120)
        blackboard[key] = out.strip()
        print(f"\n  {role}：")
        for line in blackboard[key].splitlines()[:4]:
            print("   -", line.strip())

    # 摘要化：只把两位专家的结论交给主管，不把各自的完整思考过程倒进去
    summary = "\n".join(f"{k}: {v[:120]}" for k, v in blackboard.items())
    final = chat(f"产品：{product}\n\n专家结论：\n{summary}\n\n"
                 "合并成一段 60 字以内的产品介绍。",
                 system="你是主管，只输出最终介绍。", num_predict=120)
    print("\n  主管汇总：", final[:120])
    print("\n  要点：共享黑板让各专家结果可见，摘要化防止信息爆炸。")
    print("        每个专家只看自己的任务，上下文小、更专注；主管只看摘要，不被细节淹没。")


# ============================================================
# 练习 5 · 反模式：先单后多，能两层不做三层
# ============================================================

def demo_anti_pattern():
    section("练习 5 · 反模式：一个打磨好的单 Agent 常打赢多 Agent 原型")
    task = "用一句话说明离线笔记软件对学生最大的价值。"

    # 单 Agent：一次调用直接出结果
    single = chat(task, num_predict=60)
    tok_single = count_tokens(task + single)

    # 多 Agent 原型：规划 + 两个专家 + 汇总，四次调用
    plan = chat("把任务拆成两个角度。" + task, num_predict=100)
    a = chat(task + "\n从隐私角度回答。", num_predict=60)
    b = chat(task + "\n从省钱角度回答。", num_predict=60)
    multi = chat(f"合并成一句话：{a} / {b}", num_predict=60)
    tok_multi = sum(count_tokens(x) for x in (task, task + plan, a, b, multi))

    print(f"  单 Agent : 1 次调用，约 {tok_single} tokens → {single[:60]}")
    print(f"  多 Agent : 4 次调用，约 {tok_multi} tokens → {multi[:60]}")
    print(f"  多 Agent 成本约 ×{tok_multi / max(tok_single, 1):.1f}")
    print("\n  要点：多 Agent 的伟大之处在于'分工',失败之处也在'分工'——")
    print("        沟通有损耗、上下文要摘要、错误会串联。一个 prompt 精心打磨的单 Agent，")
    print("        常常打赢粗糙的三层多 Agent。先单后多，能两层不做三层。")


# ============================================================

def main():
    print("模型:", CHAT_MODEL)
    print("今天的主线：规划 → 反思 → 分工 → 判断值不值")
    demo_plan_execute()
    demo_reflexion()
    demo_reflection_cost()
    demo_multi_agent()
    demo_anti_pattern()
    section("完成")
    print("一句话：决策能力每一层都要付额外推理成本，学会判断「值不值」比学会实现更重要。")


if __name__ == "__main__":
    main()
