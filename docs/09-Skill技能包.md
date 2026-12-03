# 阶段 9 · Skill 技能包

> 配套代码：`skill_lab.py`、`skills/hr-data-entry/`、`skills/meeting-notes/`
> 实测环境：Python 3.13 + Ollama + qwen2.5:7b，全程纯标准库，未装任何 SDK。

## Skill 解决什么问题

MCP 解决了「能力从哪来」——模型能调用外部工具。但还有个问题没解决：

> 模型**什么时候**该用哪个工具、**按什么规矩**用？

昨天的人事系统里，我们把「先预览再确认」写进了工具 description。这能工作，但描述一长，每次对话都要塞进去，而且散落在代码里没法复用。

Skill 就是把这类**领域知识打包成独立文件**，让客户端按需加载。它和 MCP 的分工是：

| | MCP | Skill |
|---|---|---|
| 回答的问题 | 能做什么 | 怎么做才对 |
| 交付物 | 可调用的工具 | SKILL.md 文档包 |
| 发现方式 | `tools/list` 协议方法 | 客户端扫目录读 frontmatter |
| 谁定义协议 | 规范写死方法名 | 只有文件格式标准，加载逻辑自己写 |
| 典型内容 | `get_employee()` | 「查员工前先确认工号，返回要脱敏」 |

**关键澄清**：Skill **不是 MCP 的方法**。MCP 规范里没有 `skills/list` / `skills/get`（早前讲义写错过，已在 07 勘误）。Skill 走的是 agentskills.io 的 SKILL.md 标准，由客户端（Cursor、Claude Code、WorkBuddy）自己发现、自己加载。

## SKILL.md 的格式

一个 Skill 就是一个目录，最低限度只有一个 `SKILL.md`：

```
skill-name/
├── SKILL.md              # 必需：元数据 + 指令正文
├── references/           # 可选：详细文档，按需加载
│   └── work-hours-rules.md
├── scripts/              # 可选：可执行脚本
└── assets/               # 可选：模板、素材
```

`SKILL.md` 顶部是 YAML frontmatter，**必须在文件第一行**：

```markdown
---
name: hr-data-entry
description: 规范人事数据查询与工时录入流程。当用户询问员工信息、需要录入或修改工时、或提到加班、请假、项目工时时使用此技能。
---

# 人事数据录入

## 核心原则
- 读操作可直接返回；写操作必须两阶段……
```

字段规范（agentskills.io 标准）：

| 字段 | 必填 | 约束 |
|---|---|---|
| `name` | ✅ | 1-64 字符，小写字母/数字/连字符，**与目录名一致**，不能连续连字符 |
| `description` | ✅ | 1-1024 字符，非空，必须同时说清「做什么」和「何时用」 |
| `license` | ❌ | 许可证名或捆绑文件引用 |
| `compatibility` | ❌ | ≤500 字符，环境要求（产品、系统包、网络） |
| `metadata` | ❌ | 自定义键值映射，如 author、version |
| `allowed-tools` | ❌ | 实验性，空格分隔的预批准工具列表 |

`description` 是重中之重——它同时承担**路由判断**的职责。写得含糊，模型就选不对技能。

## 三层渐进式披露

这是 Skill 的核心机制，也是它比「把所有提示词塞进系统提示」高效的原因：

| 层 | 内容 | 何时加载 | 实测 token |
|---|---|---|---|
| ① 元数据 | frontmatter 的 name + description | **始终**在上下文 | 120 |
| ② 正文 | SKILL.md 的 Markdown 主体 | 模型选中该技能后 | 169（meeting-notes） |
| ③ 资源 | `references/`、`scripts/`、`assets/` | 正文引用、真正需要时 | 312（工时规则） |

好处是**上下文成本随用随付**：日常对话只付 120 token 的「目录费」，处理具体任务时才展开对应细节。实测全量塞入 853 token，渐进式只用了 289 token，**省 66%**。

## 代码逐段解读

`skill_lab.py` 分四块：

### ① `parse_skill_md()` —— 手写 frontmatter 解析

不用 PyYAML，保持标准库风格。逻辑就三步：

```python
if lines[0].strip() != "---":     # 没有 frontmatter，整个文件当正文
    return fallback_meta, text

end = 找到下一个 "---" 的行号
for line in lines[1:end]:         # 每行按冒号切分成 key/value
    key, value = line.split(":", 1)
```

注意用 `utf-8-sig` 编码读文件，兼容 Windows 的 BOM。

### ② `SkillRegistry._scan()` —— 只建索引，不读正文

```python
for skill_md in sorted(self.root.glob("*/SKILL.md")):
    meta, _ = parse_skill_md(skill_md)   # 只拿元数据
    self._index[name] = {"dir": ..., "meta": meta, "body": None}
```

`body: None` 是懒加载的关键——扫描阶段**故意不读正文**，这就是第一层。

### ③ `load_body()` / `load_resource()` —— 第二、三层

```python
def load_body(self, name):
    if entry["body"] is None:             # 第一次用到才读
        _, body = parse_skill_md(entry["dir"] / "SKILL.md")
        entry["body"] = body
    return entry["body"]
```

`load_resource()` 多了个**路径越界校验**：

```python
target = (entry["dir"] / relpath).resolve()
if base not in target.parents:
    raise ValueError("资源路径越界")
```

防止 Skill 里的 `../` 路径读到技能包外的文件——这是加载外部知识包必备的安全关。

### ④ `count_tokens()` —— 用 Ollama 精确统计

```python
payload = {"model": MODEL, "prompt": text,
           "options": {"num_predict": 1}}   # 只生成 1 个 token 就停
return data["prompt_eval_count"]
```

不用估算字符数，`prompt_eval_count` 是模型的真实 token 计数，所以「省 66%」是有数据支撑的。

## 四个练习与实测结果

### 练习 1：元数据目录常驻

扫描得到 2 个技能的目录，共 120 token。这就是「知道有哪些技能」的全部成本。

### 练习 2：模型只看目录做路由

| 问题 | 模型选中 |
|---|---|
| 帮我把今天的会议记录整理成纪要 | `meeting-notes` ✅ |
| E001 今天加班 3 小时，项目是 CRM 重构，帮我录入 | `hr-data-entry` ✅ |
| 今天天气怎么样 | `NONE` ✅ |

第三个最值得注意——模型**正确地拒绝了不匹配的技能**。description 里「何时用」的描写起了作用。

### 练习 3：加载正文前后的行为差异

同一段会议记录：

**不加载技能**：模型自由发挥，输出「会议主题/讨论内容/主要参与者/会议结论」，把「设计稿周五给」同时写进了讨论和结论，重复。

**加载 meeting-notes 正文后**：严格按技能的三段式输出——

```
### 一句话摘要
本次会议决定先上线新官网的简版，并在下月增加登录功能。

### 关键决议
- 先上线新官网的简版。
- 下月增加登录功能。

### 待办清单
- 设计稿提交：张三，周五前。
- 上线简版：未指定。
- 增加登录功能：未指定。
```

变化点：区分了「决议」和「讨论」；原文没说负责人的地方如实写「未指定」，**没有编造**。这正是正文里那条规则的功劳。

### 练习 4：按需加载资源

故意给一个违规请求：`12/03/2026` 给 `E001` 录 13 小时，项目叫「随便写写」，要求直接提交。

**只看正文**：模型知道「要去查 references/work-hours-rules.md」，但**不知道具体规则**，只能复述流程、给摘要等确认。

**加载细则后**：模型逐条查出三个问题——

1. 日期 `12/03/2026` 不符合 `YYYY-MM-DD`
2. 13 小时超过单日 12 小时上限
3. 「随便写写」不在已知项目清单内

然后拒绝提交，给出修改建议。这演示了第三层的价值：**细节规则只在需要时进上下文，平时不占地方**。

## 踩坑记录：从 `code/` 目录运行报「技能目录不存在」

把 `skill_lab.py` 复制到 `ai_study/code/` 后，在该目录执行会报：

```
FileNotFoundError: 技能目录不存在：...\ai_study\code\skills
```

原因：脚本里写死了 `SKILLS_DIR = Path(__file__).resolve().parent / "skills"`。脚本原本放在仓库根目录，所以能找到同级的 `skills/`；挪进 `code/` 后，`BASE_DIR` 变成 `ai_study/code`，而 `skills/` 其实在**上一级**。

修法是让路径自己"向上找"，兼容两种布局：

```python
BASE_DIR = Path(__file__).resolve().parent

def _find_skills_dir():
    candidates = [
        BASE_DIR / "skills",           # 脚本和 skills 同级
        BASE_DIR.parent / "skills",    # 脚本在 code/ 里（归档版布局）
        Path.cwd() / "skills",         # 从其他目录运行时兜底
        Path.cwd().parent / "skills",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]

SKILLS_DIR = _find_skills_dir()
```

**通用道理**：代码里出现的相对路径，一定要想清楚「相对谁」——`Path(__file__)` 是相对脚本文件，`Path.cwd()` 是相对启动目录，两者经常不是一回事。写实验脚本时用 `__file__` 更稳，再加候选路径兜底，换目录运行就不会崩。

## 自己写 Skill 的检查清单

1. `name` 只用小写字母/数字/连字符，且和目录名一致
2. `description` 同时写清「做什么」和「何时用」，带上触发关键词
3. 正文只写「要做什么」，别写长篇背景——每行都是重复 token 开销
4. 详细规则拆到 `references/`，正文里用相对路径引用
5. 加载外部资源时做路径校验，防 `../` 越界
6. 安全：Skill 里的脚本和文档等于给模型的新指令，**只用可信来源**

## 和前面知识的连接

- **Prompt 工程**：Skill 的正文就是结构化的系统提示词，但可复用、可版本管理
- **MCP**：MCP 提供工具（能做什么），Skill 教模型怎么用好工具（怎么做才对）。两者可以组合——Skill 正文里写明「录入工时时调 `submit_work_hours`，且先 confirm=false」
- **RAG**：都是「按需取知识」，但 Skill 取的是人写的操作规程，RAG 取的是文档片段；Skill 的目录相当于一个极小的、人工维护的索引

## 下一步

- 把 `hr-data-entry` 技能接进前面的人事 Agent：让模型先路由技能，再按技能规则调 MCP 工具——**能力层 + 知识层合体**
- 用官方 SDK 或现成客户端（Cursor / WorkBuddy）加载这些 Skill，看真实客户端如何发现技能
- ComfyUI 视觉生成线仍待启动
