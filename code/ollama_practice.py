"""
阶段 2 进阶 · 用 Python 调用 qwen2.5:7b
零依赖，只用标准库 urllib 直接调 Ollama 的 HTTP API。

运行方式：python ollama_practice.py
前置条件：Ollama 正在运行，且已安装 qwen2.5:7b
"""

import json
import urllib.request
import urllib.error

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"


def chat(messages, temperature=0.8, seed=None):
    """向 Ollama 发送一次 chat 请求，返回模型回复的文本。"""
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if seed is not None:
        payload["options"]["seed"] = seed

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result["message"]["content"]
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"无法连接 Ollama（{e}）。请确认 ollama serve 正在运行。"
        ) from e


def ask(question, **kwargs):
    """单轮问答的便捷封装。"""
    return chat([{"role": "user", "content": question}], **kwargs)


# ---------------------------------------------------------------------------
# 练习 1 · 基础调用与 temperature 对比
# ---------------------------------------------------------------------------
def exercise_1():
    print("\n=== 练习 1：temperature 对生成的影响 ===")
    question = "用一个比喻解释什么是大语言模型。"

    for temp in (0.0, 0.8, 1.5):
        answer = ask(question, temperature=temp, seed=42)
        print(f"\n[temperature={temp}]\n{answer}")

    print("\n观察：temperature 越低输出越稳定，越高越发散。")
    print("固定 seed=42 是为了让对比更可控（虽然不保证完全一致）。")


# ---------------------------------------------------------------------------
# 练习 2 · 多轮对话（维护 messages 历史）
# ---------------------------------------------------------------------------
def exercise_2():
    print("\n=== 练习 2：多轮对话，模型能记住上下文 ===")
    history = [
        {"role": "system", "content": "你是一个简洁的编程助手，回答不超过两句话。"}
    ]

    turns = [
        "Python 里什么是列表推导式？",
        "那用它写一个提取偶数的例子。",
        "把刚才的例子改成函数。",
    ]

    for question in turns:
        print(f"\n你: {question}")
        history.append({"role": "user", "content": question})
        answer = chat(history, temperature=0.3)
        print(f"模型: {answer}")
        history.append({"role": "assistant", "content": answer})

    print("\n观察：第三轮它知道「刚才的例子」指的是什么，因为历史都在 messages 里。")


# ---------------------------------------------------------------------------
# 练习 3 · 结构化输出（配合 format=json）
# ---------------------------------------------------------------------------
def exercise_3():
    print("\n=== 练习 3：结构化输出 ===")
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是一个信息提取器。只输出 JSON，不要任何解释文字。"
                    "字段：name(字符串)、year(整数)、tags(字符串数组)。"
                ),
            },
            {
                "role": "user",
                "content": "Transformer 架构由 Vaswani 等人在 2017 年提出，关键词有注意力机制、序列建模。",
            },
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result["message"]["content"]
    print(f"\n原始输出:\n{content}")
    parsed = json.loads(content)
    print(f"\n解析后:\n{json.dumps(parsed, ensure_ascii=False, indent=2)}")
    print("\n观察：format='json' 让输出可被程序直接解析，这是做 Agent 的基础。")


# ---------------------------------------------------------------------------
# 练习 4 · Few-shot 提示（用示例教会模型格式）
# ---------------------------------------------------------------------------
def exercise_4():
    print("\n=== 练习 4：Few-shot 提示 ===")
    prompt = """把中文情绪分类为：正面 / 负面 / 中性。

例子：
输入：这部电影太棒了！
输出：正面

输入：等了半小时还没来，真烦。
输出：负面

输入：今天周三。
输出：中性

输入：新手机屏幕很清晰，但电池不太行。
输出："""

    answer = ask(prompt, temperature=0.1)
    print(f"\n模型输出: {answer}")
    print("\n观察：只给三个例子，模型就学会了分类格式。这就是 few-shot 的力量。")


if __name__ == "__main__":
    print(f"Ollama API 练习 · 模型 {MODEL}")
    print("=" * 50)

    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()

    print("\n全部练习完成。")
