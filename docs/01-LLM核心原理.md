# 阶段 2 · LLM 核心原理

> 目标：把实验里观察到的现象，对应到一套能自洽的解释框架。

## 一、Token：模型眼里的最小单位

模型看到的是 token 序列，不是字符。中文里一个 token 大致对应 1~2 个汉字，但具体怎么切由分词器（BPE）决定，不是等分的。

```mermaid
flowchart LR
    A["输入文本<br/>strawberry"] --> B[分词器 BPE]
    B --> C["token 序列<br/>str / aw / berry"]
    C --> D["查表映射<br/>token → 向量"]
    D --> E[模型处理]

    style B fill:#e6f1fb,stroke:#185fa5
    style D fill:#faeeda,stroke:#ba7517
```

一件事解释三个现象：

- **模型不会数数**：让模型数「strawberry 里有几个 r」会翻车，因为它看到的是 token 不是字母。
- **上下文窗口按 token 算**：qwen2.5 默认 32K tokens，贴进去的长文本消耗这个额度。
- **问法为什么重要**：不同措辞切成不同 token 序列，相当于给了模型不同的「起点」，后续生成路径就变了。

## 二、概率接龙：模型在做什么

```mermaid
flowchart LR
    A[已有 token 序列] --> B[模型计算<br/>下一个 token 概率分布]
    B --> C[按 temperature<br/>采样一个 token]
    C --> D[接在序列后面]
    D --> B
    D --> E[直到生成结束符]

    style B fill:#e6f1fb,stroke:#185fa5
    style C fill:#faeeda,stroke:#ba7517
```

每一步都在做「下一个 token 概率预测」，采样一个接上去，再预测下一步。这就是**接龙**。四个实验现象全都能解释：

- **幻觉**：模型只优化「文本看起来是否合理连贯」，不验证事实。冷门事实证据不足时，它依然按语言模型补全一个「最像答案」的答案——自信但错误。
- **JSON 输出**：能遵守格式是因为训练数据里大量出现「类似指令 → JSON」的模式，概率分布把格式约束住了。但格式对不代表内容对。
- **temperature / top_p**：控制采样随机性。temperature 高分布平，容易出奇招也容易胡说；低则确定，适合事实性任务。
- **上下文窗口**：所有 token 挤在一个窗口里，注意力计算量随长度平方增长。长文本中间部分容易被忽略——这就是 lost in the middle。

## 三、seed 的真相

seed 是**伪随机数生成器的初始值**，控制「掷骰子的手感」，不控制模型「知道什么」。

```python
answer = ask(question, temperature=temp, seed=42)
```

固定 seed 是为了**控制变量**——让 temperature 成为唯一变化的因素。但实际输出**不保证完全一致**：

1. temperature 本身改变分布形状，即使随机数相同，采样结果也不同（这正是要观察的效果）
2. GPU 浮点运算的非确定性——并行累加顺序、量化 kernel 细节引入微小偏差，几十步生成中会被放大

结论：本地推理里 seed 是「尽量复现」的辅助，不是精确控制开关。真正稳定的输出靠低 temperature + 明确提示词 + 结构化约束。

## 四、两条生成路线的对照

语言模型和图像/视频模型是两条不同的路线，但共享「条件引导」这个核心思想。

```mermaid
flowchart TB
    subgraph AR["语言模型：自回归"]
        A1["文本 → token"] --> A2["逐 token 预测"] --> A3["输出文字序列"]
    end
    subgraph DF["图像/视频：扩散"]
        B1["文本 → CLIP embedding"] --> B2["从噪声逐步去噪"] --> B3["输出像素/潜变量"]
    end
    C[共同点：都需要条件引导] -.-> A2
    C -.-> B2

    style A2 fill:#e6f1fb,stroke:#185fa5
    style B2 fill:#e1f5ee,stroke:#0f6e56
    style C fill:#faeeda,stroke:#ba7517
```

| | LLM（自回归） | 图像/视频（扩散） |
|---|---|---|
| 生成方式 | 逐 token 预测下一个 | 从噪声逐步去噪 |
| 操作空间 | token 序列 | 像素 / 潜空间 |
| 关键概念 | Token、上下文窗口 | CLIP Text Encoder、VAE、采样器、CFG、Seed |
| 共同点 | 都靠「条件」引导方向 | 同左 |

一句话串起来：**LLM 在 token 序列上做概率接龙，生图/生视频模型在潜空间里做去噪接龙，两者都靠条件引导方向。**

## 五、一个重要的代际差异：推理模型 vs 普通模型

思维链提示（「一步步思考」）对 qwen2.5:7b 有效，但对新一代推理模型是冗余的。

| | 普通指令模型（qwen2.5） | 推理模型（deepseek-r1、o3） |
|---|---|---|
| 思维链 | 要提示才展开 | 内置，通过强化学习训练 |
| 「一步步思考」 | 有效 | 冗余，官方不推荐 |
| Few-shot 示例 | 通常有帮助 | 可能有害（示例若跳过思考，模型会照抄） |
| 比喻 | 初级同事，要给步骤 | 资深同事，给目标和约束就够 |

想亲手验证：拉一个推理模型做对比

```bash
ollama pull deepseek-r1:7b
ollama run deepseek-r1:7b
```

问一道应用题，会看到它先输出一大段 `<think>` 思考过程再给答案——这就是本质区别。

下一步：进入 [API 编程入门](02-API编程入门.md)，用代码调用模型。
