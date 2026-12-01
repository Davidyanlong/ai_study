"""
Agent 工具调用实验：让模型从「只会说话」升级到「能自己动手做事」。

三个递进练习：
  1. 看懂 tool_calls —— 模型返回的结构长什么样
  2. 完整 Agent 循环 —— 定义工具 -> 模型决策 -> 执行 -> 结果喂回
  3. 多步工具链 —— 一次问题需要连续调用多个工具

前置：qwen2.5:7b 已安装（已验证支持原生 function calling）
用法：python agent_lab.py
"""
import json
import urllib.request

MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434"


# ============================================================
# 第 1 部分：定义工具（就是普通的 Python 函数）
# ============================================================

def get_weather(city: str) -> str:
    """查询天气。这里是模拟数据，真实项目里换成天气 API。"""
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
    """从公司制度知识库检索（复用之前 rag_lab 的文档）。"""
    import rag_lab
    tf_list, idf = rag_lab.build_index(rag_lab.DOCS)
    hits = rag_lab.retrieve(query, rag_lab.DOCS, tf_list, idf, top_k=1)
    if not hits:
        return "知识库中没有相关资料"
    doc = hits[0][0]
    return f"{doc['title']}：{doc['text']}"


# 注册表：模型给出工具名，我们据此找到真正的函数
TOOL_FUNCS = {
    "get_weather": get_weather,
    "calculator": calculator,
    "search_knowledge": search_knowledge,
}


# 工具清单：给模型看的「说明书」，用 JSON Schema 描述每个工具
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气情况，返回温度和天气状况",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如北京、上海"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持加减乘除和括号",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 (22+26)/2"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "检索公司内部制度文档，回答考勤、年假、报销等问题",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询的问题"}
                },
                "required": ["query"],
            },
        },
    },
]


# ============================================================
# 第 2 部分：封装 API 调用
# ============================================================

def chat(messages, tools=None):
    """调用 Ollama 的 chat 接口。传 tools 时模型可能返回 tool_calls。"""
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


SYSTEM_PROMPT = (
    "你是一个得力助手。遇到需要实时数据、精确计算或查资料的问题时，"
    "必须调用提供的工具来获取信息，不要凭记忆编造。"
    "工具返回的结果是可信的事实，请基于它给出简洁回答。"
)


# ============================================================
# 练习 1：看懂 tool_calls 的结构
# ============================================================

def exercise_1():
    print("=" * 70)
    print("练习 1：模型返回的 tool_calls 长什么样")
    print("=" * 70)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "北京今天天气怎么样？"},
    ]
    resp = chat(messages, tools=TOOLS)
    msg = resp["message"]

    print("模型 content:", repr(msg.get("content", "")))
    print("模型 tool_calls:")
    print(json.dumps(msg.get("tool_calls"), ensure_ascii=False, indent=2))
    print()
    print("观察：模型没有直接回答，而是给出了要调用的函数名和参数。")
    print("      它只是在「请求」我们帮忙执行 —— 模型自己无法运行 Python 函数。")
    print()


# ============================================================
# 练习 2：完整 Agent 循环（核心）
# ============================================================

def run_agent(question, max_steps=6, verbose=True):
    """
    Agent 循环：
      1. 把问题 + 工具清单发给模型
      2. 若模型返回 tool_calls -> 执行对应函数，把结果作为 role=tool 消息喂回
      3. 若没有 tool_calls -> 拿到最终答案，循环结束
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        resp = chat(messages, tools=TOOLS)
        msg = resp["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            if verbose:
                print(f"  [第 {step} 轮] 模型给出最终答案")
            return msg.get("content", "")

        if verbose:
            print(f"  [第 {step} 轮] 模型请求调用 {len(tool_calls)} 个工具")

        # 把模型这一轮的完整消息（含 tool_calls）加入对话历史
        messages.append(msg)

        # 逐个执行工具，把结果喂回去
        for call in tool_calls:
            func = call["function"]
            name = func["name"]
            args = func.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)

            if verbose:
                print(f"        -> 执行 {name}({args})")

            result = TOOL_FUNCS[name](**args)
            if verbose:
                print(f"        <- 返回：{result}")

            messages.append({
                "role": "tool",
                "content": result,
            })

    return "达到最大步数，仍未得到最终答案"


def exercise_2():
    print("=" * 70)
    print("练习 2：完整 Agent 循环")
    print("=" * 70)
    questions = [
        "北京今天天气怎么样？",
        "(135 + 27) * 4 等于多少？",
        "公司核心工作时间是几点？",
    ]
    for q in questions:
        print("问题：", q)
        answer = run_agent(q)
        print("答案：", answer)
        print()


# ============================================================
# 练习 3：多步工具链
# ============================================================

def exercise_3():
    print("=" * 70)
    print("练习 3：一个问题触发多次工具调用")
    print("=" * 70)
    q = "北京和上海哪个城市更热？两地气温相差多少度？"
    print("问题：", q)
    print("预期：模型需先查两次天气，再用计算器算差值")
    print()
    answer = run_agent(q)
    print("答案：", answer)
    print()


# ============================================================
# 综合项目：交互式 Agent
# ============================================================

def interactive_agent():
    print("=" * 70)
    print("综合项目：交互式 Agent（输入 q 退出）")
    print("=" * 70)
    while True:
        try:
            question = input("你：").strip()
        except EOFError:
            break
        if question.lower() in ("q", "quit", "exit"):
            print("再见")
            break
        if not question:
            continue
        answer = run_agent(question, verbose=True)
        print("助手：", answer)
        print()


def main():
    print("\nAgent 工具调用实验\n")
    exercise_1()
    exercise_2()
    exercise_3()
    interactive_agent()


if __name__ == "__main__":
    main()
