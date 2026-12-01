# 阶段 3 · API 编程入门

> 配套代码：[`code/ollama_practice.py`](../code/ollama_practice.py)
> 从「聊天玩家」进阶到「开发者」——用代码调用模型。

## 为什么用标准库而不是 SDK

这份代码刻意只用 Python 标准库 `urllib` 直接调 Ollama 的 HTTP API，零第三方依赖。目的：**看清底层就是一次 HTTP POST + JSON 解析**，不被 SDK 的封装挡住视线。

```mermaid
sequenceDiagram
    participant 你的代码
    participant urllib
    participant Ollama服务
    participant 模型

    你的代码->>urllib: 构造 JSON payload
    urllib->>Ollama服务: POST /api/chat
    Ollama服务->>模型: 加载模型并推理
    模型-->>Ollama服务: 生成 token 序列
    Ollama服务-->>urllib: 返回 JSON 响应
    urllib-->>你的代码: 解析 message.content
```

## 核心封装

```python
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"

def chat(messages, temperature=0.8, seed=None):
    payload = {
        "model": MODEL,
        "messages": messages,       # 对话历史
        "stream": False,
        "options": {"temperature": temperature},
    }
    if seed is not None:
        payload["options"]["seed"] = seed
    # ... POST 请求，返回 result["message"]["content"]
```

关键点：`messages` 是一个数组，每项有 `role`（system/user/assistant）和 `content`。模型本身**无状态**——所谓「记忆」全靠你把历史传进去。

## 四个练习

| 练习 | 内容 | 对应原理 |
|---|---|---|
| 1 | 同一问题跑 temperature = 0.0 / 0.8 / 1.5 | 概率采样：温度越高分布越平 |
| 2 | 手工维护 `history` 做三轮对话 | 上下文窗口：历史都在才「记得住」 |
| 3 | `format="json"` + 系统提示词做信息提取 | 结构化输出，Agent 的基础 |
| 4 | 三个示例做情绪分类（few-shot） | 用示例塑造行为 |

### 练习 2 的关键代码

```python
history = [{"role": "system", "content": "你是一个简洁的编程助手"}]
for question in turns:
    history.append({"role": "user", "content": question})
    answer = chat(history, temperature=0.3)
    history.append({"role": "assistant", "content": answer})
```

第三轮它知道「刚才的例子」指什么，因为历史都在 `messages` 里。如果把 `history` 清空再问，模型就答不上来——**每次请求都是全新的**。

### 练习 3 的结构化输出

```python
payload = {
    "format": "json",                    # 强制 JSON 模式
    "messages": [
        {"role": "system", "content": "只输出 JSON，字段：name/year/tags"},
        {"role": "user", "content": "..."},
    ],
    "options": {"temperature": 0.1},     # 低温度求稳定
}
```

`format="json"` 让输出可被程序直接 `json.loads()`——这是做 Agent 工具调用的基石。

## 思考题

1. 练习 1 固定了 `seed=42`，但三次输出真的完全一样吗？为什么？（答案见 [核心原理](01-LLM核心原理.md) 的 seed 章节）
2. 练习 2 里清空 `history` 再问「刚才的例子」，模型还能答上来吗？

运行：

```bash
python code/ollama_practice.py
```
