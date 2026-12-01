"""
阶段 2 进阶 · 提示工程实验室
在 ollama_practice.py 的基础上，系统对比各种提示技巧的效果差异。

零依赖，只用标准库。运行：python prompt_lab.py
"""

import json
import urllib.request
import urllib.error

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"


def chat(messages, temperature=0.3, json_mode=False):
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["message"]["content"]


def ask(prompt, **kwargs):
    return chat([{"role": "user", "content": prompt}], **kwargs)


# ---------------------------------------------------------------------------
# 实验 1 · 角色设定：给模型一个身份，输出风格立刻不同
# ---------------------------------------------------------------------------
def experiment_1():
    print("\n=== 实验 1：角色设定 ===")
    question = "代码 review 时应该关注哪些方面？"

    print("\n[朴素提示]")
    print(ask(question))

    print("\n[角色提示：资深 Python 技术负责人]")
    print(ask(
        "你是一位有 10 年经验的 Python 技术负责人，正在给团队做代码 review 培训。"
        "请用工程师能直接落地的方式回答：" + question
    ))

    print("\n观察：角色设定改变了语气、深度和视角，但事实内容可能相近。")


# ---------------------------------------------------------------------------
# 实验 2 · 思维链：让模型"一步步想"，推理类任务提升明显
# ---------------------------------------------------------------------------
def experiment_2():
    print("\n=== 实验 2：思维链 (Chain of Thought) ===")
    problem = (
        "一个水果摊有 3 个苹果，我又买了 2 袋苹果，每袋 4 个，"
        "然后送出去 5 个。现在还剩几个苹果？"
    )

    print("\n[直接问答案]")
    print(ask(problem + "\n只回答数字。"))

    print("\n[要求一步步推理]")
    print(ask(problem + "\n请一步步写出你的计算过程，最后给出答案。"))

    print("\n观察：后者把中间步骤显式生成出来，相当于给自己更多「思考空间」。")


# ---------------------------------------------------------------------------
# 实验 3 · Few-shot 的进阶：用示例定义"输出格式"而不仅是"分类"
# ---------------------------------------------------------------------------
def experiment_3():
    print("\n=== 实验 3：Few-shot 定义复杂格式 ===")
    prompt = """把日志行解析成结构化字段。严格按照示例的格式输出。

输入: 2026-11-26 10:30:15 [ERROR] Database connection failed
输出: {"level": "ERROR", "time": "10:30:15", "message": "Database connection failed"}

输入: 2026-11-26 10:31:02 [WARN] Retrying request, attempt 2
输出: {"level": "WARN", "time": "10:31:02", "message": "Retrying request, attempt 2"}

输入: 2026-11-26 10:32:44 [INFO] Server started on port 8080
输出:"""

    result = ask(prompt, json_mode=True)
    print(f"\n输出: {result}")
    parsed = json.loads(result)
    print(f"解析后: {json.dumps(parsed, ensure_ascii=False)}")
    print("\n观察：三个示例就把「解析规则」教给了模型，不需要写一行解析代码。")


# ---------------------------------------------------------------------------
# 实验 4 · 自我校验：让模型检查自己的输出
# ---------------------------------------------------------------------------
def experiment_4():
    print("\n=== 实验 4：自我校验 ===")
    task = "写一个函数，判断字符串是否是回文（忽略大小写和空格）。"

    first = ask(task)
    print(f"\n[第一次生成]\n{first}")

    check_prompt = (
        "下面是某模型写的代码。请逐行检查它的正确性，"
        "重点看边界情况（空字符串、纯空格、大小写）。"
        "如果有 bug，指出并给出修正版；如果没有，明确说「没有发现问题」。\n\n"
        + first
    )
    print(f"\n[自我校验]\n{ask(check_prompt)}")

    print("\n观察：自我校验能抓出一部分低级错误，但不保证全部正确。")


# ---------------------------------------------------------------------------
# 综合项目 · 代码审查助手（把上面的技巧组合起来）
# ---------------------------------------------------------------------------
def code_reviewer(code):
    """输入一段代码，返回结构化的审查报告（JSON）。"""
    system_prompt = (
        "你是一位资深的 Python 代码审查专家。你的审查风格严格、具体、可落地。\n"
        "你只会指出真实存在的问题，不会为了凑数而编造问题。\n"
        "如果没有任何问题，issues 返回空数组。"
    )
    user_prompt = f"""请审查下面这段代码，严格按以下 JSON 格式输出，不要任何其他文字：

{{
  "summary": "一句话总体评价",
  "issues": [
    {{"severity": "high 或 medium 或 low", "line": 行号整数, "problem": "问题描述", "suggestion": "修改建议"}}
  ],
  "score": 1 到 10 的整数
}}

待审查代码：
{code}"""

    result = chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        json_mode=True,
    )
    return json.loads(result)


def project():
    print("\n=== 综合项目：代码审查助手 ===")
    sample_code = """def get_user_age(users, name):
    for u in users:
        if u['name'] == name:
            return u['age']
    return 0

def batch_process(items):
    results = []
    for i in items:
        results.append(get_user_age(i, 'Alice') * 2)
    return results
"""
    print("待审查代码：")
    print(sample_code)
    report = code_reviewer(sample_code)
    print("\n审查报告：")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    print("提示工程实验室 · 模型 " + MODEL)
    print("=" * 60)

    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    project()

    print("\n全部实验完成。")
