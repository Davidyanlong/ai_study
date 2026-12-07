# 阶段 10 · 最小可用 Harness

> 架构定位：把前九个阶段的零件装进**同一个骨架**。这是整个学习的主线高潮——从「会写单个实验」到「会搭一个 Agent」。

## Harness 是什么（先正名）

一句话公式：

```
Agent = Model + Harness
```

Model 负责「怎么想」，Harness 是围绕模型的那层代码，负责「怎么跑」。你之前写的 `agent_lab.py` 已经是个玩具版 Harness；今天要做的是把三个零件装进一个工程级骨架。

**Harness 有两义，别搞混**：

| | Agent Harness（工位） | Eval Harness（考场） |
|---|---|---|
| 干什么 | 让模型真的干活 | 批量出题打分 |
| 代表 | Claude Code、OpenHands、我们的 `harness_lab.py` | `lm-evaluation-harness` |
| 关注 | 可控、可观测、可回滚 | 可复现、可对比 |

我们学的是前者。四者分工记牢：**Harness 管怎么跑，Skill 管会什么，MCP 管用什么工具，Model 管怎么想**。

## 今天拼的三个零件

| 零件 | 来自 | 提供什么 |
|---|---|---|
| 决策循环 | `agent_lab.py` | 模型 → 工具 → 回灌 → 再判断 |
| MCP 协议客户端 | `mcp_client_ollama.py` | `tools/list` / `tools/call`，能力层 |
| 技能加载器 | `skill_lab.py` | 三层渐进式披露，知识层 |

之前它们各自能跑，但互相不知道对方存在。Harness 就是把它们编排起来的那层代码——**代码本身不新，新的是编排逻辑**。

## 统一主循环的五个动作

```
① 路由：只看技能目录（元数据），选一个技能 → 没合适的就 NONE
② 加载：选中才读 SKILL.md 正文；正文引用 references/ 时按需再读细则
③ 决策：把「技能正文（规则）+ 工具清单（能力）」一起交给模型
④ 执行：模型说调哪个工具，就通过 MCP 发 tools/call，不直接调本地函数
⑤ 回灌：工具结果塞回 messages，让模型进入下一轮判断
```

关键点：**知识（Skill）和能力（MCP）在③这一步合流**。模型拿着操作规程看着工具清单，才知道「该怎么调、按什么规则调」。这就是为什么写操作能自动走出「先预览后确认」——规则在正文里，工具在清单里，模型自己会把两者对上。

## 代码逐段解读

### ① `Trace` 类 —— 行车记录仪

```python
class Trace:
    def log(self, event, **fields):
        rec = {"seq": ..., "t": round(time.time()-self.start, 3),
               "event": event, **fields}
        self.events.append(rec)
        print(...)
```

每一步决策记一行结构化日志：`seq` 序号、`t` 相对耗时、`event` 事件类型、`fields` 上下文。事件类型有 `route` / `skill_loaded` / `resource_loaded` / `decide` / `tool_result` / `final` / `stop`。

为什么重要：Agent 出问题时，你要能回答「它当时看到了什么、为什么这么选」。没有 trace，调试就是在黑暗里猜。生产环境的 trace 还会落到文件/数据库，这里是直接打印 + 内存留存。

### ② `route_skill()` —— 第一层元数据常驻

```python
catalog = registry.catalog_text()   # 只有 name + description，157 字符
system = ROUTER_SYSTEM + catalog
resp = ollama_chat([...])           # 单独一次模型调用，只做路由
```

注意这里**只读了元数据，没读正文**——这正是渐进式披露的第一层。路由是一次独立的轻量模型调用，输出被正则收敛到合法技能名或 `NONE`。

为什么要收敛：模型可能输出「hr-data-entry」「使用 hr-data-entry 技能」「HR-DATA-ENTRY」等各种形式，用 `re.search(rf"\b{name}\b", answer, re.I)` 匹配合法清单，匹配不上就当 `NONE`。**允许模型自由表达，但框架只接受枚举值**——这是 Harness 的边界感。

### ③ `run_harness()` 的技能加载段 —— 第二、三层

```python
if skill != "NONE":
    body = registry.load_body(skill)          # 第二层
    system += f"\n\n## 操作规程...\n{body}"
    if "references/" in body and re.search(r"录入|工时|校验|提交", question):
        rules = registry.load_resource(skill, ref.group(1))   # 第三层
        system += f"\n\n## 按需加载的细则...\n{rules}"
```

两个细节：

- 技能正文是**拼进 system 消息**的——它就是一段结构化的系统提示词，但可复用、可版本管理
- 第三层资源的加载条件写死在骨架里（正文提到 `references/` 且问题涉及录入/工时）。这是教学简化；生产系统可以让模型自己决定加载哪个资源，或由检索层判断

### ④ 主循环 —— 决策与执行

```python
for step in range(1, max_steps + 1):
    resp = ollama_chat(messages, tools=ollama_tools)
    msg = resp["message"]
    calls = msg.get("tool_calls") or []

    if not calls:              # 终止条件 2：模型说话了
        return msg.get("content", ""), trace

    messages.append(msg)       # 带 tool_calls 的消息必须存
    for call in calls:
        result = client.call_tool(name, args)     # MCP 执行
        messages.append({"role": "tool", "content": result})  # 回灌
```

和 `agent_lab.py` 几乎一样，只有两处升级：

1. 工具来自 `client.list_tools()` 经 `mcp_tools_to_ollama()` 翻译，不再是本地硬编码的函数表
2. 每次调用都记 trace

`messages.append(msg)` 不能省——下一轮模型要知道自己刚才调了什么。

### ⑤ 终止判断 —— 四种收场方式

```python
# 1. 超时
if time.time() > deadline: return "⏱ 超时...", trace
# 2. 模型不再调工具 → 正常结束
if not calls: return content, trace
# 3. 重复调用检测
signature = (name, json.dumps(args, sort_keys=True))
if signature == last_signature: repeat_count += 1
if repeat_count >= 2: return "⚠ 检测到重复调用...", trace
# 4. 循环自然走完 → max_steps 兜底
return "已达最大步数...", trace
```

**「会死循环的 Agent 一定会死循环」**——只要你给它足够的步数。模型可能因为工具结果不符合预期而反复重试，也可能误解指令连发十个相同调用。骨架必须自己设置停止条件，不能指望模型自觉。

重复调用检测用 `(工具名, 参数规范化 JSON)` 做签名，连续 3 次相同就判定死循环。这样即使模型真的按用户说的「反复查 10 次」，骨架也会拦下来。

## 四个练习与实测结果

用 qwen2.5:7b（temperature 默认）实测，全部跑通。

### 练习 1：端到端 —— 技能 + 工具合体

问题：`查一下员工 E001 的信息，告诉我姓名、部门和联系方式`

```
[trace 01 | + 7.02s] route  reply='hr-data-entry' chosen='hr-data-entry' catalog_chars=157
[trace 02 | + 7.02s] skill_loaded  skill='hr-data-entry' body_chars=384
[trace 03 | + 9.78s] decide  step=1 tool_calls=['get_employee']
[trace 04 | + 9.78s] tool_result  tool='get_employee' args={'employee_id': 'E001'}
[trace 05 | +12.76s] final  step=2
```

回答：张伟 / 技术部 / 后端工程师 / `138****5678`（已脱敏）。总耗时 12.76 秒，5 步轨迹。

**注意手机号**：脱敏发生在 MCP Server 端，原始数据从没进过模型上下文。Skill 正文里写了「敏感字段必须脱敏」，Server 端也做了脱敏——双保险。

### 练习 2：写操作逼出「先预览后确认」

问题：`帮员工 E002 录入 2026-12-05 的 8 小时工时，项目是 CRM 重构。先给我摘要，别直接提交`

```
[trace 01] route → hr-data-entry
[trace 02] skill_loaded  body_chars=384
[trace 03] resource_loaded  path='references/work-hours-rules.md' chars=413
[trace 04] decide  tool_calls=['submit_work_hours']
[trace 05] tool_result  args={'confirm': False}
           result='⚠️ 这是写操作，尚未执行...带 confirm=true 重新调用以确认写入'
[trace 06] final  给出摘要，请用户确认
```

模型**自己**传了 `confirm=false`，没直接提交。两道保险同时生效：

1. Skill 正文写了「写操作必须先给摘要」
2. 工具 description 写了「必须先 confirm=false 预览」
3. Server 端还有校验兜底——即使模型传 `confirm=true`，没有前置预览记录也会拒

### 练习 3：无关问题，路由 NONE

问题：`今天天气怎么样？我只是随便问问`

```
[trace 01] route  reply='NONE' chosen='NONE'
[trace 02] final  step=1  不加载技能、不调工具
```

答案如实说无法查实时天气。**路由层的作用是省成本**：不相关的任务不会白白加载技能正文和工具清单进上下文。

### 练习 4：重复调用被当场拦下

问题：`查员工 E001 的工时，再查一次，反复查 10 次`（人为设 `max_steps=1`）

```
[trace 04] decide  step=1  tool_calls=[get_work_hours × 10]
[trace 05..] tool_result 相同参数返回相同结果
[trace 07] stop  reason='repeated_call' note='连续 3 次相同调用，判定为死循环'
```

模型**真的发了 10 个相同的 `get_work_hours` 调用**——它忠实执行了「反复查 10 次」这个指令。是骨架的重复调用检测在第 3 次时把它拦下，返回 `⚠ 检测到重复调用，已主动终止`。

这个实验最直观地说明：**护栏必须写在骨架里**。如果只靠 system prompt 说「不要重复调用」，模型在用户明确要求重复时照样会照做。

## 从 Harness 到生产：还差什么

今天这个骨架是最小可用版，已经具备 Agent 的核心形态。后面三个阶段继续补：

| 阶段 | 补什么 | 对应于 |
|---|---|---|
| 11 | 语义记忆升级（切块/混合检索/重排序） | 让 Agent 能查真正的知识库 |
| 12 | 工作记忆 + 情景记忆 | 记住上下文、跨会话记住用户 |
| 13 | 规划 / 反思 / 多 Agent | 处理复杂任务，失败后换路径 |
| 14 | 治理与评测 | 权限、限流、审计，以及 Eval Harness |

## 穿插：对照 smolagents 看「最小循环」

源码解剖能力域的第一个对象是 HuggingFace 的 `smolagents`（约 1000 行，核心思想 CodeAct「代码即动作」）。今天可以先建立一条对照锚点：

| 我们的 `harness_lab.py` | smolagents 的对应 |
|---|---|
| `run_harness()` 主循环 | `MultiStepAgent.run()`：推理 → 执行 → 观察 |
| `messages` 列表存历史 | `agent.memory` 存 steps |
| `client.call_tool()` | `executor()` 执行动作 |
| `Trace` 日志 | `monitor` 输出每一步 |

差别在动作格式：我们用 JSON 工具调用，smolagents 让模型直接写 Python 代码当动作（CodeAct）。代码能表达循环、条件、组合多个工具，比 JSON 更紧凑——但必须用沙箱执行。这部分留到源码解剖专项展开。

## 自己搭 Harness 的检查清单

1. 模型只负责决策，执行、校验、终止**全部在骨架里**
2. 技能路由和正文加载分离，元数据常驻、正文按需
3. 工具结果必须回灌 `messages`，不能只打印
4. 四种终止条件齐全：正常完成 / max_steps / 超时 / 重复调用
5. 每一步都记 trace，出事能回溯
6. 敏感操作在 Server 端兜底，别指望模型或提示词

## 下一步

- **阶段 11 · 语义记忆升级**：把阶段 5-6 的检索算法升级成真正的知识库工程（切块、混合检索、重排序），并作为可插拔记忆层挂进今天这个 Harness
- 源码解剖：读 smolagents 的 `run()` 主循环，和今天的 `run_harness()` 逐行对照
- 每次学完记得更新 `LEARNING_PLAN.md`：勾选知识点、补会话记录、重算统计
