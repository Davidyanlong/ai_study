# 阶段 7 · Agent 工具调用

> 配套代码：[`code/agent_lab.py`](../code/agent_lab.py)
> 从「模型只能说话」跃迁到「模型能自己动手做事」。

## Agent 是什么

```mermaid
flowchart TB
    Q[用户问题] --> L[LLM + 工具清单<br/>决定调哪个工具]
    L -->|不需要工具| A[最终答案]
    L -->|需要工具| T[输出 tool_calls]
    T --> E[执行 Python 函数]
    E --> R[把结果作为 role=tool 消息喂回]
    R --> L

    style L fill:#e6f1fb,stroke:#185fa5
    style E fill:#e1f5ee,stroke:#0f6e56
    style A fill:#faeeda,stroke:#ba7517
```

**Agent = LLM（决策）+ 工具（执行）+ 循环（反馈）**

模型只负责决定「调什么函数、传什么参数」——它自己无法运行 Python 函数。我们的代码负责执行，再把结果喂回去让它继续判断。

## 原生 function calling

实测确认 qwen2.5:7b 支持 Ollama 原生工具调用。传 `tools` 参数后，模型返回结构化 `tool_calls`：

```json
{
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_x26wzkkf",
        "function": {
          "name": "get_weather",
          "arguments": {"city": "北京"}
        }
      }
    ]
  }
}
```

注意 `content` 是空的——模型这一轮不打算说话，只想调工具。

## 工具定义：函数 + 说明书

每个工具有两部分：

**1 · 真正的 Python 函数**

```python
def get_weather(city: str) -> str:
    fake_db = {"北京": "晴，22 摄氏度", "上海": "多云，26 摄氏度", ...}
    return fake_db.get(city, f"{city}：暂无天气数据")
```

**2 · 给模型看的 JSON Schema 说明书**

```python
TOOLS = [{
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
}]
```

`description` 写得清不清楚，直接决定模型会不会选对工具。

## Agent 循环（核心代码）

```python
def run_agent(question, max_steps=6):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        resp = chat(messages, tools=TOOLS)
        msg = resp["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:                 # 没有工具调用 → 最终答案
            return msg.get("content", "")

        messages.append(msg)               # 把模型的 tool_calls 加入历史
        for call in tool_calls:
            func = call["function"]
            args = func.get("arguments", {})
            result = TOOL_FUNCS[func["name"]](**args)   # 执行函数
            messages.append({              # 结果喂回
                "role": "tool",
                "content": result,
            })
    return "达到最大步数"
```

`max_steps` 防止工具调用死循环——这是 Agent 必备的安全阀。

## 三个练习

| 练习 | 内容 |
|---|---|
| 1 | 打印 `tool_calls` 原始结构，看懂模型返回的「请求」 |
| 2 | 完整循环：天气查询 / 计算器 / 知识库检索三个工具 |
| 3 | 多步工具链：一个问题触发多次调用 |

### 实测输出

```
问题：北京今天天气怎么样？
  [第1轮] 模型请求调用 1 个工具
        -> 执行 get_weather({'city': '北京'})
        <- 返回：晴，22 摄氏度
  [第2轮] 模型给出最终答案：今天北京晴天，22摄氏度

问题：北京和上海哪个城市更热？相差多少度？
  [第1轮] 模型请求调用 2 个工具
        -> get_weather({'city': '北京'})  → 晴，22℃
        -> get_weather({'city': '上海'})  → 多云，26℃
  [第2轮] 答案：上海更热，相差 4 度
```

**一个有意思的细节**：我准备了计算器工具，但模型算 `26-22` 时**没调用它**，直接自己算对了。工具调用是有成本的决策，不是能调就调——模型会判断「这个减法太简单」。

## 三个内置工具

| 工具 | 作用 | 备注 |
|---|---|---|
| `get_weather` | 查天气 | 模拟数据，真实项目换成天气 API |
| `calculator` | 算表达式 | 用 `eval` 但限制字符集，注意安全 |
| `search_knowledge` | 查公司制度 | 复用 `rag_lab.py` 的知识库 |

第三个工具实现了 **RAG + Agent 的结合**——Agent 把知识库当成一个工具来用。这是很实用的模式：模型自己判断什么时候需要查资料。

## 两个思考题

1. 把 `search_knowledge` 的 `description` 改模糊（比如「查东西」），再问「年假有多少天」——模型还会不会选对工具？
2. 如果想让模型**必须**用计算器（即使简单减法），提示词该怎么写？

## 运行

```bash
python code/agent_lab.py
```

前三个练习自动跑，最后进入交互式模式，输入 `q` 退出。
