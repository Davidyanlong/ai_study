# 阶段 8 附篇 · MCP 实战：把人事系统开放给 AI

> 配套代码：[`code/hr_mcp_server.py`](../code/hr_mcp_server.py) · [`code/hr_agent.py`](../code/hr_agent.py)
> 从「懂协议」到「能落地」——真实业务 MCP 服务的开发套路。

## 场景与目标

假设有一个人事管理系统，希望 AI 能：

- **读**：查员工信息、按部门搜人、查工时
- **写**：录入工时、修改工时

难点不在协议（阶段 8 已经解决），而在这四件事：

```mermaid
flowchart TB
    AI[qwen2.5] --> S[hr_mcp_server.py]
    S --> DB[(SQLite 人事库)]
    S --> G1[① 参数校验<br/>日期/范围/工号]
    S --> G2[② 数据脱敏<br/>手机号打码]
    S --> G3[③ 写操作确认<br/>两阶段提交]
    S --> G4[④ 审计日志<br/>谁在何时改了什么]
    style S fill:#faeeda,stroke:#ba7517
    style G3 fill:#faecf7,stroke:#d85a30
```

## 第一步：工具拆分 —— 职责单一

不要做一个「万能工具」`hr_operation(action, params)`。拆成五个语义清晰的工具：

| 工具 | 类型 | 说明 |
|---|---|---|
| `get_employee(employee_id)` | 读 | 按工号查详情 |
| `search_employees(dept, name, status)` | 读 | 搜索员工列表 |
| `get_work_hours(id, start, end)` | 读 | 查工时明细+合计 |
| `submit_work_hours(...)` | 写 | 录入工时，需确认 |
| `update_work_hours(record_id, ...)` | 写 | 修改工时，需确认 |

**为什么拆**：description 是写给模型看的「使用说明书」。工具越单一，模型越容易判断该调哪个。万能工具会让模型困惑，还必须传一个 `action` 字符串——等于把路由判断硬塞给模型。

## 第二步：description 是关键提示词

```python
{
    "name": "submit_work_hours",
    "description": "录入新工时。这是写操作：必须先以 confirm=false 调用获取摘要，"
                   "用户确认后再以 confirm=true 调用才会真正写入。",
    ...
}
```

这段描述直接决定了模型的行为。实测：模型看到后，会先老老实实调 `confirm=false`，把摘要展示给用户，等用户说"确认"才调 `confirm=true`。

**规律**：MCP 工具定义里的 `description`，本质上是系统提示词的一部分。写清楚"什么时候用、有什么副作用、怎么安全用"，比任何外部提示词都有效。

## 第三步：四道安全关卡

### ① 参数校验（防呆 + 防注入）

```python
try:
    datetime.strptime(work_date, "%Y-%m-%d")
except ValueError:
    return "错误：日期格式必须是 YYYY-MM-DD"
if not (0 < hours <= 24):
    return "错误：工时必须在 0 到 24 之间"
```

数据库查询**必须参数化**：

```python
# ✅ 正确：参数化，用户输入当数据
conn.execute("SELECT ... WHERE id=?", (employee_id,))

# ❌ 错误：f-string 拼进 SQL，可被注入
conn.execute(f"SELECT ... WHERE id='{employee_id}'")
```

### ② 敏感信息脱敏

```python
def mask_phone(phone):
    return phone[:3] + "****" + phone[-4:]
```

原则：**在 Server 端脱敏**，不要指望模型自觉。原始手机号根本不进 LLM 上下文。

### ③ 写操作两阶段确认

这是人事场景最重要的机制。流程：

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as AI
    participant S as MCP Server
    U->>A: 帮我录 8 小时工时
    A->>S: submit_work_hours(confirm=false)
    S-->>A: ⚠️ 待录入摘要
    A->>U: 请核对：张伟 12-03 8h MCP项目
    U->>A: 确认
    A->>S: submit_work_hours(confirm=true)
    S-->>A: ✅ 已录入
```

代码里的开关：

```python
if not confirm:
    return "⚠️ 这是写操作，尚未执行。" + summary + "\n确认请带 confirm=true 重新调用。"
```

> 补充：2026-07-28 规范提供了更正式的 **MRTR（多轮往返请求）** 模式——服务器返回 `resultType: "input_required"` 和 `inputRequests`，客户端带答案重试。教学版用 `confirm` 参数达到同样效果，生产环境建议用规范模式。

### ④ 审计日志

```python
def audit(action, detail):
    conn.execute("INSERT INTO audit_log (ts, action, detail) VALUES (?,?,?)", ...)
```

人事数据受合规约束，「谁在什么时候改了什么」必须可追溯。

## 第四步：用户认证与授权

前面四道关解决的是「工具怎么用得安全」，还缺最关键的一问：**「当前是谁在问？」**
模型只是代理人，真正的权限属于使用它的人。

### ① token 放哪里：只走协议层，不进模型上下文

最容易犯的错，是把 token 设计成一个工具参数：

```python
# ❌ 千万别这样
get_employee(employee_id="E001", token="hr-admin-xxx")
```

一旦 token 进了工具参数，它就会出现在 `messages` 历史里，
模型看得到、可能复述出来、还会被写进日志和训练集。

正确做法：放在 JSON-RPC 的 `params._meta` 里。

```python
# Client 侧（mcp_client_ollama.py 只改了这两行）
if self.auth_token:
    request["params"]["_meta"]["hr.ai/authToken"] = self.auth_token
```

```python
# Server 侧取回
token = (params.get("_meta") or {}).get("hr.ai/authToken")
```

**模型全程不知道 token 存在**——它只看到工具返回结果，看不到请求头。
这也呼应了 2026-07-28 规范「无状态、每个请求自带上下文」的设计：
`_meta` 就是放这类元信息的地方，网络端换成 HTTP 头同样适用。

### ② 从 .env 读取身份表（零依赖）

```
.env                 ← 本地真实配置，已被 .gitignore 忽略
.env.example          ← 模板，只有占位符，可以进 Git
```

```env
HR_MCP_TOKEN=hr-admin-7f3a9c2e
HR_TOKENS={"hr-admin-7f3a9c2e":{"user":"陈主管","role":"admin","employee_id":"E000"},
           "emp-zhang-a1c9e7b3":{"user":"张伟","role":"employee","employee_id":"E001"}}
```

标准库没有 dotenv，手写 10 行就够：

```python
def load_dotenv(path):
    data = {}
    with open(path, encoding="utf-8-sig") as fh:   # 兼容 Windows BOM
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                data[key.strip()] = value.strip().strip('"').strip("'")
    return data
```

> 教学用的是写死的假 token。生产环境必须 `secrets.token_urlsafe(32)` 随机生成，
> 并改用密钥管理服务 / OAuth，静态 token 只是理解原理的脚手架。

### ③ 认证：协议层统一拦截

```python
def authenticate(params):
    meta = params.get("_meta") or {}
    token = meta.get("hr.ai/authToken")
    if not token:
        raise AuthError(-32001, "未认证：缺少 _meta['hr.ai/authToken']")
    info = TOKEN_USERS.get(token)
    if not info:
        raise AuthError(-32001, "认证失败：token 无效")
    return {"user": info["user"], "role": info["role"],
            "employee_id": info.get("employee_id")}
```

`handle_request` 里 `server/discover` 保持公开（让客户端能探测服务器），
其余方法全部先认证，失败返回 JSON-RPC error：

```json
{"jsonrpc":"2.0","id":2,
 "error":{"code":-32001,"message":"认证失败：token 无效"}}
```

### ④ 授权分两层，别只做一层

**第一层：裁剪工具清单**——让模型从一开始就看不到的工具，根本不可能调用。

```python
def visible_tools(ctx):
    if ctx["role"] in ("admin", "hr"):
        return TOOLS                       # 5 个
    hidden = {"search_employees", "update_work_hours"}
    return [t for t in TOOLS if t["name"] not in hidden]   # 员工只剩 3 个
```

`tools/list` 按身份返回不同清单，`tools/call` 也要再查一次（防止直接猜工具名调用）。

**第二层：校验数据范围**——即使工具能用，也不能看别人的数据。

```python
def assert_can_view(ctx, employee_id):
    if ctx["role"] not in ("admin", "hr") and ctx["employee_id"] != employee_id:
        raise PermissionError(f"无权查看其他员工（{employee_id}）的信息")
```

越权包成 MCP 结果里的 `isError: true` 返回，而不是协议错误——
这样模型能读到「权限不足」并如实告诉用户，而不是直接崩掉对话。

### ⑤ 审计要记「谁」

```python
def audit(action, detail, ctx):
    actor = ctx["user"]       # 从认证上下文拿，绝不信工具参数传来的用户名
    ...
```

老数据库没有 `actor` 列时用 `PRAGMA table_info` 检测并 `ALTER TABLE` 补列，
避免 `CREATE TABLE IF NOT EXISTS` 对旧表无效的经典坑。

## 第五步：对接真实系统

教学示例用 SQLite。换真实人事系统时：

| 教学版 | 生产版 |
|---|---|
| `sqlite3.connect(...)` | `requests.get("https://hr-api/employees/...", headers=token)` |
| 本地 DB 文件 | 企业数据库 / SaaS API |
| `.env` 静态 token | OAuth 2.1 / 企业 SSO，token 可轮换可撤销 |
| 按角色裁剪 5 个工具 | 按岗位动态下发工具清单，权限由后端二次判定 |
| 审计写本地 SQLite | 审计写独立只追加日志，防篡改 |

**协议层和工具定义完全不用动**——这正是 MCP 的价值：能力来源可替换。

剩下的生产化工作：

- **网络传输**：换成 Streamable HTTP，部署成服务，加 OAuth 和 Origin 校验
- **限流与超时**：防止模型循环调用把 HR 系统打爆
- **敏感字段白名单**：明确哪些字段能返回给模型，白名单优于黑名单
- **审计不可篡改**：独立日志服务，而不是和业务库放一起

## 实测结果

跑 `python hr_agent.py`，五个场景全部通过：

1. 读操作：查员工返回脱敏手机号 `138****5678`；搜部门返回 Markdown 表格；查工时自动合计 15.5 小时
2. 防呆：错误日期 / 不存在工号 / 工时 30 小时，全部被拦下
3. 两阶段确认：`confirm=false` 只给摘要不写入，`confirm=true` 才真正落库，再查验证写入成功
4. 模型自主走确认流程：qwen2.5 看到 description 后，先给摘要等用户同意，没有越权写入
5. 认证授权：无 token / 错 token 被拒（-32001）；管理员看到 5 个工具、员工只看到 3 个；员工查同事、给同事录工时、调用被裁剪工具全部被拦；模型看到「权限不足」后如实向用户解释；审计日志记录操作者是「陈主管」而非匿名

**关键观察**：场景 5 里模型尝试查 E002，工具调用照样发出去了，但 Server 返回「权限不足」，模型最终回答「您没有权限查看其他员工的信息」。这说明**安全必须在服务端做**——提示词和工具裁剪都只是减少误用，真正的闸门是服务端的校验。

## 附篇：改成 Streamable HTTP 网络版

stdio 版是「Client 亲手启动 Server，走管道」。网络版是「Server 独立跑着，Client 只发 HTTP」。
**JSON-RPC 消息本身一个字不用改，变的只有信封。**

### 两个文件，两个终端

```bash
# 终端 1：先启动服务端（独立进程）
python hr_mcp_http_server.py

# 终端 2：再跑客户端
python hr_mcp_http_client.py
python hr_mcp_http_client.py --agent   # 顺便让本地模型经 HTTP 调工具
```

### 一次请求的完整样子

```http
POST /mcp HTTP/1.1
Host: 127.0.0.1:1234
Content-Type: application/json
Accept: application/json, text/event-stream
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: get_employee
Authorization: Bearer hr-admin-7f3a9c2e

{
  "jsonrpc": "2.0", "id": 3, "method": "tools/call",
  "params": {
    "name": "get_employee",
    "arguments": {"employee_id": "E001"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {"name": "hr-http-client", "version": "1.0.0"}
    }
  }
}
```

注意 token 走 **HTTP 头**，不在 JSON body 里，更不会进模型上下文。

### 服务端只加了一层「桥」

业务层 `handle_request()`、鉴权、授权、审计**完全复用**，HTTP 版只做三件新事：

```python
# ① 校验头与 body 一致（网关不用解析 JSON 就能路由）
if hdr_method != method:        → 400
if hdr_name != body_name:       → 400
if version != "2026-07-28":     → 400

# ② Accept 必须同时声明两种响应格式
if "application/json" not in accept or "text/event-stream" not in accept:  → 406

# ③ 最关键的一行：把 Bearer token 塞回 _meta，让业务层无感
auth = self.headers.get("Authorization", "")
if auth.lower().startswith("bearer "):
    req["params"]["_meta"]["hr.ai/authToken"] = auth[7:].strip()
```

第 ③ 行是整套设计的关键：**传输层负责翻译身份，业务层只认 `_meta`**。
所以 stdio 版和 HTTP 版共用同一套鉴权代码，没有任何重复实现。

### 和 stdio 版对照

| | stdio 版 | HTTP 版 |
|---|---|---|
| 谁启动谁 | Client 用 `Popen` 拉起 Server | Server 独立运行，Client 只连接 |
| 通信 | stdin/stdout 管道 | `POST http://127.0.0.1:1234/mcp` |
| token | `_meta.hr.ai/authToken` | `Authorization: Bearer`（服务端翻译成 `_meta`） |
| 响应 | 一行 JSON | JSON 或 SSE 流（客户端两种都支持） |
| 生命周期 | `client.close()` 杀子进程 | 没有进程可杀，无状态 |
| 上层 Agent 代码 | `chat_once(client, ...)` | `agent_loop(client, ...)` 几乎一样 |

### 实测结果

```
服务可达：hr-mcp-server v1.1.0，协议 2026-07-28
[无 token]      → -32001 未认证
[错误 token]    → -32001 认证失败
[管理员]        → 5 个工具，查 E001 正常（手机号脱敏）
[员工]          → 3 个工具，查自己 OK，查同事被拒
[模型经 HTTP]   → 技术部搜索走 tools/call，模型整理出自然语言答案
[员工+模型]     → 模型发出越权调用，被服务端拦下，如实告知用户
```

头校验也逐条验证过：方法不匹配 400、工具名不匹配 400、版本错误 400、
Accept 缺 SSE 406、Content-Type 错误 415。

> 生产化提醒：这里绑的是 `127.0.0.1`，只给本机用。真要对外暴露必须加 TLS、
> OAuth 2.1 和 Origin 白名单——服务端已实现 Origin 校验防 DNS 重绑定，这是最低限度的保护。

## 附篇 2：接入 Cursor 这样的真实 IDE

自己写的 Client 能跑不算数，能被 Cursor / Claude Desktop 这类 IDE 识别才算真正「开放」。

### 配置文件放哪

| 范围 | 路径 | 用途 |
|---|---|---|
| 项目级 | `<项目根>/.cursor/mcp.json` | 随仓库提交，全队共用同一套工具 |
| 全局 | `~/.cursor/mcp.json`（Windows 是 `C:\Users\<用户名>\.cursor\mcp.json`） | 个人跨项目常用工具 |

两个文件顶层都是 `mcpServers`，每个键就是 IDE 里显示的服务器名。

### 我们仓库里的配置

```json
{
  "mcpServers": {
    "hr-stdio": {
      "command": "python",
      "args": ["${workspaceFolder}/code/hr_mcp_server.py"],
      "envFile": "${workspaceFolder}/.env",
      "env": { "PYTHONIOENCODING": "utf-8" }
    },
    "hr-http": {
      "url": "http://127.0.0.1:1234/mcp",
      "headers": { "Authorization": "Bearer hr-admin-7f3a9c2e" }
    }
  }
}
```

- `hr-stdio`：Cursor 自己启动 Python 子进程，用 `envFile` 把 `.env` 里的 `HR_MCP_TOKEN` 注入进去
- `hr-http`：Server 要先手动跑起来（`python hr_mcp_http_server.py`），Cursor 只发 HTTP 请求
- 变量插值：`${workspaceFolder}`、`${userHome}`、`${env:NAME}` 都能用

**密钥提醒**：教学仓库里直接写了假 token。真实项目要写 `Bearer ${env:HR_MCP_TOKEN}`，
从 shell 环境变量读，配置文件本身可以安心提交。另外 `envFile` 只对 stdio 有效，
HTTP 型服务器只能用 `${env:...}` 或 OAuth。

### 为了让 IDE 认出来，服务端做了三处兼容改造

这三处不是可选优化，是**不改就连不上**的硬要求：

```python
# ① token 回退：IDE 不会往 _meta 里塞我们的私有字段
token = meta.get("hr.ai/authToken") or os.environ.get("HR_MCP_TOKEN")
```

```python
# ② 兼容 initialize 握手：IDE 可能仍用 2025 版协议发 initialize
if method in ("server/discover", "initialize"):
    return ok({...})
```

```python
# ③ 通知不回包：notifications/initialized 没有 id，回一行会让协议错位
if not isinstance(req, dict) or "id" not in req:
    continue
```

第 ② 条特别值得记住：我们教的是 2026-07-28 无握手规范，但**真实客户端可能还发旧版握手**。
工程上要兼容两头，不能只认自己文档里的写法。

### 验证是否接上

1. 完全退出 Cursor 再启动（改配置必须重启，只开新聊天窗口不够）
2. Settings → Customize → MCP Tools，看 `hr-stdio` 是否列出 5 个工具
3. 在 Agent 里问「查一下员工 E001 的信息」，回答里应该真正调用了 `get_employee`

**常见故障：**

| 症状 | 原因 |
|---|---|
| 服务器列表里没有 | JSON 末尾多了逗号，或写成了 `servers` 而不是 `mcpServers` |
| 连上但工具调用报未认证 | stdio 没注入 `HR_MCP_TOKEN`，检查 `envFile` 路径 |
| 一直转圈无响应 | 服务端对通知回了多余一行，协议错位（已修复） |
| HTTP 那条 401 | 没先启动 `hr_mcp_http_server.py`，或 token 不匹配 |

## 附篇 3：Cursor 是怎么知道 MCP 有哪些能力的？

核心一句话：**Server 主动「报菜名」，Cursor 按协议问出来**——没有硬编码，也没有猜测。

下面是抓自我们这个 Server 的真实报文，把三步过程完整暴露出来。

### 第一步：`initialize` —— 声明「我有哪类能力」

Cursor 一连上就发 `initialize`，Server 回：

```json
"capabilities": {
  "tools": { "listChanged": false }
}
```

这只是**能力类别的声明**——相当于说「我这边有 tools 这一类能力」，还不告诉 Cursor 具体有什么工具。`listChanged: false` 表示工具清单不会变，Cursor 不用订阅更新通知。

> 按 2026-07-28 规范，正式方法是 `server/discover`；但 IDE 可能仍发旧版 `initialize`，所以两种我们都认。

### 第二步：`tools/list` —— 拿到具体清单

这才是「知道有哪些能力」的关键一步。Server 返回 5 个工具：`get_employee`、`search_employees`、`get_work_hours`、`submit_work_hours`、`update_work_hours`。每个工具长这样（真实报文）：

```json
{
  "name": "get_employee",
  "description": "按工号查询员工详细信息（姓名、部门、职位、脱敏手机号、状态）。用户问某个人的情况时用。",
  "inputSchema": {
    "type": "object",
    "properties": {
      "employee_id": {
        "type": "string",
        "description": "工号，如 E001"
      }
    },
    "required": ["employee_id"]
  }
}
```

三个字段各有分工：

| 字段 | 谁用 | 作用 |
|---|---|---|
| `name` | 模型 | 决定调哪个函数 |
| `description` | **模型** | 判断「什么时候该用它」——它本质是提示词 |
| `inputSchema` | 模型 + 客户端 | JSON Schema，告诉模型参数怎么填、哪些必填 |

这也解释了第二步反复强调的那句话：**工具的 `description` 就是提示词**。Cursor 把它原样塞给模型，模型靠这段描述做路由判断。写得含糊，模型就选错工具——跟改系统提示词是一个道理。

### 第三步：格式转换 —— 变成模型能用的工具

Cursor 内部把 `inputSchema` 转成自家模型支持的 function calling 格式。这一步我们手写过一模一样的：

```python
def mcp_tools_to_ollama(tools):
    return [{"type": "function",
             "function": {"name": t["name"],
                          "description": t["description"],
                          "parameters": t["inputSchema"]}}
            for t in tools]
```

差别只是字段名：MCP 叫 `inputSchema`，Ollama 叫 `parameters`。**Cursor 内部做的就是这件事，只是封装好了你看不见**。之后模型决定调用，Cursor 发 `tools/call`。

### 为什么这个设计重要

因为能力是**运行时发现**的：你在 Server 里加一个工具，重启一下，Cursor 那边自动就多出一个工具，不用改 Cursor 一行代码。这正是 MCP 说的 M×N → M+N。

两个延伸：

- `listChanged: true` 时，Server 可以在清单变化时发 `notifications/tools/list_changed`，Cursor 收到就重新拉一次，连重启都不用
- 另外两类原语走 `resources/list` 和 `prompts/list`，发现机制完全一样，只是返回的东西不同

回看我们写的代码：`collect_tools()` 其实就是手动版的 Cursor 发现过程——`discover()` 拿能力、`list_tools()` 拿清单、`mcp_tools_to_ollama()` 做转换。现在你知道 Cursor 在背后干什么了。

## 下一步

- **阶段 9 · Skill 技能包**：把「怎么安全操作人事系统」这类领域知识打包成 SKILL.md
- 把本 Server 注册到 WorkBuddy 的 `mcp.json`，让我直接调用你写的工具
- 用官方 Python SDK 重写一遍，对比手写版理解工程化封装
