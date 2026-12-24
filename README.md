# 大语言模型学习之旅

> 从「会用模型」到「懂原理」再到「能做应用」的完整记录。
> 所有代码均可本地运行，配套讲义含流程图与逐行讲解。

这是一个边学边记的仓库，记录从零开始学习大语言模型的全过程。路线是**理论 + 实践配对推进**：每个概念都配一个能亲手跑的实验，先看现象、再讲原理。

> 📌 **完整大纲与进度追踪**：[`LEARNING_PLAN.md`](LEARNING_PLAN.md) —— 131 个知识点按六条能力线科学拆分，含掌握标准、完成日期、每次学习的会话记录。当前进度 **100/131（76%）**，④ Harness 工程 31 个知识点全部完成。每次学完请更新该文件。

---

## 学习路线图

```mermaid
flowchart LR
    A[阶段 1<br/>环境搭建] --> B[阶段 2<br/>核心原理]
    B --> C[阶段 3<br/>API 编程]
    C --> D[阶段 4<br/>提示工程]
    D --> E[阶段 5<br/>RAG 检索增强]
    E --> F[阶段 6<br/>语义检索]
    F --> G[阶段 7<br/>Agent 工具调用]
    G --> M[阶段 8<br/>MCP 协议]
    M --> S[阶段 9<br/>Skill 技能包]
    S --> H10[阶段 10<br/>最小 Harness]
    H10 --> H11[阶段 11<br/>知识库工程]
    H11 --> H12[阶段 12<br/>记忆系统]
    H12 --> H13[阶段 13<br/>规划与多 Agent]
    H13 --> H14[阶段 14<br/>治理与评测]
    H14 -.进行中.-> H15[阶段 15<br/>调参实验]

    style A fill:#e1f5ee,stroke:#0f6e56
    style B fill:#e6f1fb,stroke:#185fa5
    style E fill:#e6f1fb,stroke:#185fa5
    style M fill:#faeeda,stroke:#ba7517
    style S fill:#faeeda,stroke:#ba7517
    style H10 fill:#e1f5ee,stroke:#0f6e56
    style H11 fill:#e1f5ee,stroke:#0f6e56
    style H12 fill:#e1f5ee,stroke:#0f6e56
    style H13 fill:#e1f5ee,stroke:#0f6e56
    style H14 fill:#e1f5ee,stroke:#0f6e56
    style H15 fill:#f1efe8,stroke:#888780,stroke-dasharray: 4 4
```

两条主线交织推进：

```mermaid
flowchart TB
    subgraph 语言模型线["语言模型线（已完成）"]
        L1[Ollama + qwen2.5:7b] --> L2[Token / 概率接龙 / 幻觉]
        L2 --> L3[HTTP API 调用]
        L3 --> L4[提示工程]
        L4 --> L5[TF-IDF RAG]
        L5 --> L6[向量语义检索]
        L6 --> L7[Agent 工具调用]
        L7 --> L8[MCP 标准协议]
    end
    subgraph 视觉生成线["视觉生成线（待启动）"]
        V1[ComfyUI Desktop 已装] --> V2[待下载 SDXL 模型]
        V2 --> V3[文生图 / 图生视频]
    end
```

---

## 进度状态

| 阶段 | 主题 | 状态 | 配套代码 |
|---|---|---|---|
| 1 | 环境搭建（Ollama、模型下载） | ✅ 完成 | — |
| 2 | LLM 核心原理（Token、概率、幻觉） | ✅ 完成 | — |
| 3 | API 编程入门 | ✅ 完成 | [`ollama_practice.py`](code/ollama_practice.py) |
| 4 | 提示工程 | ✅ 完成 | [`prompt_lab.py`](code/prompt_lab.py) |
| 5 | RAG 检索增强（TF-IDF） | ✅ 完成 | [`rag_lab.py`](code/rag_lab.py) · [`idf_ablation.py`](code/idf_ablation.py) |
| 6 | 语义检索（embedding） | ✅ 完成 | [`semantic_rag.py`](code/semantic_rag.py) |
| 7 | Agent 工具调用 | ✅ 完成 | [`agent_lab.py`](code/agent_lab.py) |
| 8 | MCP 协议入门（手写 Client/Server） | ✅ 完成 | [`mcp_server_minimal.py`](code/mcp_server_minimal.py) · [`mcp_client_ollama.py`](code/mcp_client_ollama.py) |
| 8+ | MCP 实战：人事系统（含 .env token 认证、角色授权、审计留痕） | ✅ 完成 | [`hr_mcp_server.py`](code/hr_mcp_server.py) · [`hr_agent.py`](code/hr_agent.py) · [`.env.example`](.env.example) |
| 8++ | MCP 网络版：Streamable HTTP（独立服务、Bearer 鉴权） | ✅ 完成 | [`hr_mcp_http_server.py`](code/hr_mcp_http_server.py) · [`hr_mcp_http_client.py`](code/hr_mcp_http_client.py) |
| 9 | Skill 技能包（SKILL.md + 三层渐进式披露） | ✅ 完成 | [`skill_lab.py`](code/skill_lab.py) · [`skills/`](skills/) |
| 10 | 最小可用 Harness（Skill + MCP 合体、终止判断、轨迹日志） | ✅ 完成 | [`harness_lab.py`](code/harness_lab.py) |
| 11 | 知识库工程（切块、混合检索、RRF、精排、带毒防御、挂进 Harness） | ✅ 完成 | [`kb_lab.py`](code/kb_lab.py) |
| 12 | 记忆系统（四层模型、草稿板、上下文压缩、情景记忆+元数据过滤、遗忘、跨会话偏好） | ✅ 完成 | [`memory_lab.py`](code/memory_lab.py) |
| 13 | 规划、反思与多 Agent（Plan-and-Execute、Reflexion、多 Agent 分工、反模式） | ✅ 完成 | [`plan_lab.py`](code/plan_lab.py) |
| 14 | 治理与评测（最小权限/人工闸门/熔断、模型提案代码裁决、黄金数据集、三维评分、步骤级评分、回归对比、两种 Harness、trace） | ✅ 完成 | [`guard_lab.py`](code/guard_lab.py)、[`eval_lab.py`](code/eval_lab.py) |
| 15 | 调参实验（softmax 与 temperature、top_p/top_k、seed、重复惩罚、提示词 vs 参数；含 Python 作用域/解包补强） | 🔄 进行中（讲义与代码已就位，实测待填） | [`tuning_lab.py`](code/tuning_lab.py) · [`python_scope_lab.py`](code/python_scope_lab.py) · [`python_dict_unpack_lab.py`](code/python_dict_unpack_lab.py) |
| 16x | 视觉生成（ComfyUI） | ⏳ 待启动 | — |

---

## 目录结构

```
ai_study/
├── README.md              # 本文件：总览与索引
├── LEARNING_PLAN.md       # 学习总纲：科学拆分 + 进度追踪（主索引）
├── docs/                  # 各阶段讲义（含流程图、代码讲解）
│   ├── 00-环境搭建.md
│   ├── 01-LLM核心原理.md
│   ├── 02-API编程入门.md
│   ├── 03-提示工程.md
│   ├── 04-RAG检索增强.md
│   ├── 05-语义检索.md
│   ├── 06-Agent工具调用.md
│   ├── 07-MCP协议入门.md
│   ├── 08-MCP实战-人事系统.md
│   ├── 09-Skill技能包.md
│   ├── 10-Harness最小可用.md
│   ├── 11-知识库工程.md
│   ├── 12-记忆系统.md
│   ├── 13-规划与多Agent.md
│   ├── 14-治理与评测.md
│   └── 15-调参实验.md
├── code/                  # 全部可运行的实验代码
│   ├── ollama_practice.py
│   ├── prompt_lab.py
│   ├── rag_lab.py
│   ├── idf_ablation.py
│   ├── semantic_rag.py
│   ├── agent_lab.py
│   ├── mcp_server_minimal.py
│   ├── mcp_client_ollama.py
│   ├── hr_mcp_server.py
│   ├── hr_agent.py
│   ├── hr_mcp_http_server.py
│   ├── hr_mcp_http_client.py
│   ├── skill_lab.py
│   ├── harness_lab.py
│   ├── kb_lab.py                  # 阶段 11：知识库工程（KB_EMBED_MODEL 可切换向量模型）
│   ├── embed_benchmark.py         # 中文 embedding 模型横向实测
│   ├── memory_lab.py              # 阶段 12：记忆系统（草稿板/压缩/情景记忆/遗忘/跨会话）
│   ├── plan_lab.py                # 阶段 13：规划/反思/多 Agent/反模式
│   ├── guard_lab.py               # 阶段 14 上：权限/闸门/熔断/代码裁决/trace
│   ├── eval_lab.py                # 阶段 14 下：黄金数据集/三维评分/步骤级/回归
│   ├── tuning_lab.py              # 阶段 15：推理参数对照（支持 .env 的 TUNING_MODEL / --model）
│   ├── loss_lab.py                # 附：loss 交叉熵与梯度下降直觉（纯标准库）
│   ├── python_scope_lab.py        # Python 补强：global 与默认参数绑定时机
│   └── python_dict_unpack_lab.py  # Python 补强：字典解包 ** 与浅拷贝
├── skills/                # Skill 技能包示例（SKILL.md 标准）
│   ├── hr-data-entry/     # 含 references/ 按需资源
│   └── meeting-notes/
├── .cursor/mcp.json       # 接入 Cursor 等 IDE 的服务器清单
└── diagrams/              # 独立流程图源码（Mermaid .mmd）
    └── *.mmd
```

---

## 硬件与环境

- **显卡**：RTX 3070（8GB 显存）—— 7B 量化模型可完全放入显存
- **系统**：Windows 11
- **Python**：3.13
- **本地模型**（存于 D 盘）：
  - `qwen2.5:7b` —— 主力聊天模型，中文强，32K 上下文
  - `deepseek-r1:7b` —— 推理模型，带原生思维链
  - `bge-m3` —— **默认嵌入模型**，1024 维，中文/多语言强（实测同义词 4/4 命中）
  - `nomic-embed-text` —— 旧嵌入模型，768 维，已弃用；仅保留作反面案例与对照基线
- **视觉工具**：ComfyUI Desktop 已安装，生图模型待下载

---

## 快速开始

```bash
# 1. 确认 Ollama 服务在跑，首次使用先拉默认向量模型
ollama list
ollama pull bge-m3

# 2. 进入任意实验代码目录
cd code

# 3. 运行练习（按阶段顺序）
python ollama_practice.py
python prompt_lab.py
python rag_lab.py
python idf_ablation.py
python semantic_rag.py
python agent_lab.py
python kb_lab.py              # 阶段 11：知识库工程（需 qwen2.5 + embedding 模型）
python embed_benchmark.py     # 中文 embedding 模型横向对比
python memory_lab.py          # 阶段 12：记忆系统（需 qwen2.5 + bge-m3）
python plan_lab.py            # 阶段 13：规划/反思/多 Agent（需 qwen2.5）
python guard_lab.py           # 阶段 14 上：治理护栏（需 qwen2.5）
python eval_lab.py            # 阶段 14 下：评测（需 qwen2.5）

# 向量模型默认已是 bge-m3，直接跑即可；切回旧模型可复现历史反面案例
KB_EMBED_MODEL=nomic-embed-text python kb_lab.py
```

> 所有代码仅用 Python 标准库 + Ollama HTTP API，无需第三方依赖。默认向量模型为 **`bge-m3`**（1024 维，先 `ollama pull bge-m3`）；实测中文同义词命中 4/4，旧的 `nomic-embed-text` 仅 2/4。为什么弃用 nomic、换模型时索引要怎么重建，见 [`docs/11-知识库工程.md`](docs/11-知识库工程.md) §12；横向数据见同讲义 §4.2。

---

## 核心心法

学完这一轮，最值得记住的三句话：

1. **LLM 在做概率接龙**——它预测下一个 token，不查数据库。幻觉、问法敏感、JSON 输出，全都能在这套框架里解释。
2. **RAG 不是让模型更聪明，而是给它看答案**——检索相关片段拼进提示词，让模型「看着资料答题」。
3. **Agent = LLM（决策）+ 工具（执行）+ 循环（反馈）**——模型负责决定调什么函数，代码负责执行，结果喂回去让它继续判断。
4. **MCP = 工具的 USB-C 接口**——把写死在自己代码里的工具，变成运行时可发现、来自任意厂商的标准服务。一行的差别（直接调函数 → 发协议消息），隔开的是「私有脚本」和「开放生态」。
5. **护栏必须是确定性代码**——检索到的文本是数据不是命令；提示词只能「请求」模型忽略注入，不能「保证」。真正有效的防御（权限、脱敏、来源白名单）都写在模型之外的代码层。
6. **RAG 答「不知道」，记忆答「记不住」**——客观知识放共享知识库，个人经历按 user 隔离；重要事实要落盘，别只活在对话摘要里。多用户场景下，元数据过滤是隐私底线，不是优化项。
7. **先单后多，能两层不做三层**——规划、反思、多 Agent 每层都要付额外推理成本（实测多 Agent token ×4.2）。7B 心算会错但写过程能算对，说明「显式步骤」有效却不保证准确，精确计算该交给代码工具。学会判断「值不值」，比学会实现更重要。
8. **没有护栏不敢上线，没有评测就是自我感觉良好**——模型只提案、代码做裁决，权限/闸门/熔断/审计不依赖模型自觉；改了东西用同一份黄金数据集量，别信「我觉得」。步骤级评分能抓出「最终答案对但路由错」这种被掩盖的隐患。考场（Eval Harness）决定能不能上线，工位（Agent Harness）决定上线后好不好用。
