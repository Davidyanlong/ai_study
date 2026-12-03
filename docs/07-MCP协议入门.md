# 阶段 8 · MCP 协议入门

> 配套代码：[`code/mcp_server_minimal.py`](../code/mcp_server_minimal.py) · [`code/mcp_client_ollama.py`](../code/mcp_client_ollama.py)
> 把昨天手写的「私有工具协议」升级成行业标准。

## 为什么要学 MCP

昨天的 `agent_lab.py` 里，我们自己定义了工具、自己写 dispatch、自己把结果喂回去。能用，但有个致命问题：**这套约定只属于我们自己**。

换个 AI 应用（Cursor、Claude、VS Code）想用同样的工具？得重写一遍。反过来，别人写好的工具我们想用？也得重写一遍。M 个应用 × N 个工具 = M×N 次集成。

MCP（Model Context Protocol）把这个乘法变成加法：

```mermaid
flowchart LR
    subgraph 没有MCP["没有 MCP：M × N"]
        A1[应用1] --- T1[工具A]
        A1 --- T2[工具B]
        A2[应用2] --- T1
        A2 --- T2
    end
    subgraph 有MCP["有 MCP：M + N"]
        B1[应用1] --> C[MCP 协议]
        B2[应用2] --> C
        C --> S1[工具A]
        C --> S2[工具B]
    end
```

一句话：**MCP 是 AI 应用的 USB-C**——工具写一次，任何兼容 MCP 的宿主都能插上用。

## 三个角色

| 角色 | 是什么 | 我们的例子 |
|---|---|---|
| **Host 宿主** | 用户直接用的 AI 应用，掌管模型和权限 | `mcp_client_ollama.py`（它内置了 qwen2.5） |
| **Client 客户端** | 宿主为每个 Server 建的连接器 | 同文件里的 `MCPClient` 类 |
| **Server 服务器** | 暴露工具/数据/提示词的程序 | `mcp_server_minimal.py` |

一个 Host 可以连多个 Server，每个 Server 互相隔离——这是规范刻意设计的安全边界。

## 三个原语

Server 能提供三类能力，按「谁说了算」区分：

| 原语 | 谁触发 | 副作用 | 例子 |
|---|---|---|---|
| **Tools 工具** | 模型自己决定 | 通常有 | 查天气、发邮件、改数据库 |
| **Resources 资源** | 应用按 URI 读取 | 只读 | 一个文件、一段日志 |
| **Prompts 提示词** | 用户用 `/` 显式调用 | 无 | `/review-pr` 展开成审查模板 |

我们今天只用 Tools——它是目前用得最多的原语。

## 关键：2026-07-28 规范变了

网上大部分 MCP 教程是旧的，学之前必须知道这版改了什么：

- ❌ **不再有 `initialize` 握手**——以前客户端要先跟服务器「你好→你好」握手三轮，现在每个请求自带版本号，直接开干
- ❌ **服务器不再主动向客户端发请求**——需要用户输入时返回 `resultType: "input_required"`，客户端带着答案重试（叫 MRTR 多轮往返）
- ✅ **新增 `server/discover`**——想先知道服务器支持什么，就调这个
- ✅ **新增 `resultType` 字段**——每个结果都要标 `"complete"` 或 `"input_required"`

我们手写的代码完全按新规范来，不会教过时写法。

## 踩坑记录：中文 Windows 的编码问题

实测时踩过一个坑，值得记下来。报错长这样：

```
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb2 in position 115
```

**原因**：Client 用 `encoding="utf-8"` 读 Server 的 stdout，但 Server 作为子进程启动时，中文 Windows 默认用 GBK 输出。UTF-8 去解码 GBK 的中文字节，直接崩在工具描述的第一个汉字上。

**为什么"我的机器上能跑"**：开发环境如果恰好设了 `PYTHONIOENCODING=utf-8`（Linux/macOS 默认就是），子进程会跟着用 UTF-8，问题被掩盖；换到中文 Windows 就暴露。

**修法**：启动子进程时强制注入环境变量，保证两端编码一致：

```python
env = os.environ.copy()
env["PYTHONIOENCODING"] = "utf-8"
self.proc = subprocess.Popen(
    [sys.executable, script_path],
    ...,
    encoding="utf-8",
    env=env,   # ← 关键
)
```

这是一类通用问题：**只要涉及进程间用文本交换数据，就必须显式统一编码**，别依赖系统默认值。

## 传输层：我们选 stdio

同样的 JSON-RPC 消息可以走两种传输：

- **stdio**：把 Server 当本地子进程启动，stdin/stdout 逐行交换 JSON。本地开发首选，零网络开销
- **Streamable HTTP**：Server 部署在 URL 上，HTTP POST 通信，适合远程，用 OAuth 认证

我们用 stdio——代码最简单，能看清协议本质。注意一个坑：**Server 的 stdout 只能输出 JSON**，任何调试打印都要写到 stderr，否则会破坏协议。

## 练习 1：server/discover —— 服务器自我介绍

```python
info = client.discover()
```

客户端发出的原始消息（注意 `_meta` 里自带版本，这就是新规范不用握手的原因）：

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "server/discover",
  "params": {
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {"name": "ollama-mcp-lab", "version": "1.0.0"}
    }
  }
}
```

服务器回答：我是 `minimal-mcp-server`，支持 2026-07-28 版本，提供 tools 能力。

## 练习 2：tools/list —— 工具清单

这就是模型能看到的东西。重点看字段名的差异：

```json
{
  "name": "calculator",
  "description": "计算数学表达式，支持加减乘除和括号",
  "inputSchema": {                    ← MCP 叫 inputSchema
    "type": "object",
    "properties": {...},
    "required": ["expression"]
  }
}
```

而 Ollama（昨天 agent_lab.py）里这个字段叫 `parameters`。所以 Client 里有个关键翻译函数：

```python
def mcp_tools_to_ollama(mcp_tools):
    return [{
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["inputSchema"],   ← 就改这一个字段名
        }
    } for t in mcp_tools]
```

**MCP 和 function calling 的关系**：function calling 是模型的能力（模型输出结构化请求），MCP 是把这些函数从应用外部提供进来的标准层。两者不冲突，是上下游。

## 练习 3：tools/call —— 手动调用

绕开模型，直接在协议层调一次工具：

```python
result = client.call_tool("calculator", {"expression": "(135 + 27) * 4"})
```

请求走 `tools/call` 方法，服务器返回：

```json
{
  "resultType": "complete",
  "content": [{"type": "text", "text": "648"}]
}
```

注意结果不是裸字符串，而是 `content` 数组——里面可以放文本、图片、资源链接等多种类型。

## 练习 4：完整链路 —— 模型通过 MCP 调工具

这是最激动人心的部分。数据流：

```mermaid
flowchart TB
    Q[用户问题] --> L[qwen2.5 + MCP工具清单]
    L -->|决定调用| C1[MCP tools/call 请求]
    C1 --> S[MCP Server 执行函数]
    S --> C2[MCP 结果 content 数组]
    C2 --> B[翻译成 role=tool 消息]
    B --> L
    L -->|不需要工具| A[最终答案]
```

核心代码在 `run_agent()`，对比昨天的 `agent_lab.py`：

```python
# 昨天：直接调本地函数
result = TOOL_FUNCS[name](**args)

# 今天：通过 MCP 协议调（函数可能在别的进程、别的机器、别人写的）
result = client.call_tool(name, args)
```

就这一行之差，但意义完全不同——工具从「写死在自己代码里」变成「运行时动态发现、可来自任意厂商」。

实测结果：

| 问题 | 模型的动作 |
|---|---|
| 北京今天天气怎么样？ | 调 get_weather 一次 |
| (135+27)*4 等于多少？ | 调 calculator 一次 |
| 公司核心工作时间？ | 调 search_knowledge 一次 |
| 北京和上海哪个更热？相差多少？ | **并行调 get_weather 两次**，再算差值 |

## 协议方法速查：固定的是协议，自由的是业务

MCP 服务确实有固定的方法名——但**固定的只是协议层，业务层完全由你定义**。这个分工正是「不同客户端能互通」的根本原因。

### 协议层：规范写死的方法名

按 2026-07-28 最新版：

| 方法 | 作用 | 我们的 Server |
|---|---|---|
| `server/discover` | 声明能力，**服务端必须实现**、客户端可选调用 | ✅ |
| `tools/list` | 列出工具 | ✅ |
| `tools/call` | 调用工具 | ✅ |
| `resources/list` / `resources/read` | 列出、读取资源 | ❌ 未实现 |
| `prompts/list` / `prompts/get` | 列出、获取提示词模板 | ❌ 未实现 |
| `subscriptions/listen` | 长连接通知流（新版新增） | ❌ 未实现 |
| `notifications/subscriptions/acknowledged` | `listen` 流的首条确认（新增） | ❌ 未实现 |

注意消息类型分三种：**请求**（有 id，必须回复）、**结果**（`resultType: "complete"` 或 `"input_required"`）、**通知**（无 id，不回复）。前面踩过的「通知不回包」坑就属于第三类——多回一行会让协议错位。

> 一个更正：规范说 `server/discover` 是**服务端必须实现**、客户端可以选调。我们前面把它当成「可选的探测方法」，方向说反了；好在代码里实现了，不影响使用。

### 2026-07-28 移除的方法（别学旧写法）

| 已移除 | 替代方案 |
|---|---|
| `initialize` / `notifications/initialized` | `server/discover`，或干脆不发现直接用 |
| `ping` | 无替代 |
| `logging/setLevel` | stderr / OpenTelemetry |
| `resources/subscribe` / `unsubscribe` | `subscriptions/listen` |
| `Mcp-Session-Id` 头 | 无状态，每个请求自带 `_meta` |

这里有个有意思的工程矛盾：我们后来**故意把 `initialize` 又加回去**了——规范删了它，但 Cursor 这类 IDE 可能仍在发旧握手。真实工程里经常要两头兼容，不能只照着规范文本写。

### 扩展方法（不在核心规范里）

- `elicitation/create` —— 服务端向客户端**请求额外输入**（MRTR 多轮往返里真正的方法名，2026-07-28 规范里就有）
- `tasks/get` / `tasks/update` / `tasks/cancel` —— Tasks 扩展，处理长任务

> **勘误**：早前版本这里写过「`skills/list` / `skills/get` 是 Skills 扩展，2026-09-11 定稿」。查官方规范确认**不存在这两个方法**——MCP 里没有 skills 原语。Skill 是独立的 SKILL.md 标准（agentskills.io），由客户端自己发现和加载，**不走 MCP 协议**。阶段 9 会讲清楚两者的分工。

### 业务层：完全由你定义

`tools/list` 返回的数组里，`name`、`description`、`inputSchema` 全是 Server 作者自己定的。**客户端不预设任何工具名**——它完全看清单。这就是「换一个 Server 不用改客户端」的原因。

### 顺带固定的还有这些

- JSON-RPC 外壳：`{"jsonrpc":"2.0","id":1,"method":"...","params":{...}}`
- HTTP 头：`MCP-Protocol-Version`、`Mcp-Method`、`Mcp-Name`、`Accept`，且**头与 body 必须一致**，否则 400（附篇里实测过）
- 新版 `tools/list` 结果应带 `ttlMs` 和 `cacheScope` 缓存提示，教学版做了简化

### 对照我们的代码

`hr_mcp_server.py` 的 `handle_request()` 就是这些方法分派：

```python
if method in ("server/discover", "initialize"):  # 发现（含旧版兼容）
if method == "tools/list":                        # 列清单
if method == "tools/call":                        # 调工具
```

想加 `prompts/list` 支持？加一个 `if` 分支，再在 `capabilities` 里声明 `"prompts": {}`，**骨架完全不用动**——这就是协议固定带来的好处。

## 下一步

**阶段 9 · Skill 技能包**：MCP 解决「能力从哪来」，Skill 解决「知识怎么装」。学会把领域经验打包成 SKILL.md，用渐进式披露让模型按需加载。
