# 阶段 5 · RAG 检索增强生成

> 配套代码：[`code/rag_lab.py`](../code/rag_lab.py) · [`code/idf_ablation.py`](../code/idf_ablation.py)
> 把「幻觉」从现象变成你能亲手解决的问题。

## 核心思想

RAG = 检索 → 增强 → 生成。模型不需要变聪明，只是「看着答案答题」。

```mermaid
flowchart TB
    subgraph 建库["建库阶段（离线）"]
        D[知识库文档] --> T[切词 tokenize]
        T --> I[建 TF-IDF 索引<br/>tf_list + idf]
    end
    subgraph 问答["问答阶段（在线）"]
        Q[用户问题] --> QT[切词 + 向量化]
        QT --> S[与文档算相似度]
        I --> S
        S --> R[取 top_k 相关片段]
        R --> P[拼进提示词：<br/>资料 + 问题]
        P --> M[LLM 生成]
    end

    style I fill:#e6f1fb,stroke:#185fa5
    style R fill:#faeeda,stroke:#ba7517
    style M fill:#e1f5ee,stroke:#0f6e56
```

知识库用的是一家虚构公司「星海科技」的内部制度——模型训练时没见过，所以裸问必然瞎编，对比才干净。

## 四个函数串起整条链路

### 1 · `tokenize` — 分词

```python
def tokenize(text):
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
```

- 中文**按单字**切（年假 → 年、假）
- 连续数字/字母**按整体**（15 不被拆成 1 和 5）
- 标点全部丢弃，英文转小写

这是**教学简化**。真实项目用 jieba 分词或 embedding。后果：检索「年假」和「年龄」共享「年」字，产生噪音。好处是升级时只改这个函数，后面三个函数一行不用动。

### 2 · `build_index` — 建权重

```python
def build_index(docs):
    n = len(docs)
    tf_list, df = [], Counter()
    for doc in docs:
        tokens = tokenize(doc["title"] + " " + doc["text"])
        tf = Counter(tokens)
        tf_list.append(tf)
        df.update(tf.keys())        # ★ 每篇每词只记一次
    idf = {word: math.log((n + 1) / (count + 1)) + 1
           for word, count in df.items()}
    return tf_list, idf
```

产出两样东西：每篇的词频表 `tf_list` + 每个词的稀有度 `idf`。

**关键点 `df.update(tf.keys())`**：传的是 `.keys()`（去重后的词），所以一篇文档里「年」出现 9 次也只给 df 贡献 1——统计的是「词出现在几篇文档」（DF），不是「总共出现几次」（TF）。写成 `df.update(tf)` 会让 DF 失真。

### 3 · IDF 公式的思想

$$\text{IDF}(w) = \log\frac{n+1}{df(w)+1} + 1$$

```mermaid
flowchart LR
    A["比值<br/>(n+1)/(df+1)"] --> B["取对数<br/>压缩极端值"]
    B --> C["+1 保底<br/>权重不为0"]
    C --> D[稀有度分数]

    style A fill:#e6f1fb,stroke:#185fa5
    style D fill:#faeeda,stroke:#ba7517
```

来自**信息论**：一个事件越罕见，发生时携带的信息量越大。词也一样——「的」每篇都有，看到它什么也推断不了；「核聚变」只在一篇出现，看到就能锁定。

- `+1` 平滑：防除零，让常见词和稀有词差距别太大
- `log`：压缩尺度。大语料 n=100 万时稀有词比值是 100 万，log 后是 13.8——保留顺序，压平极端值
- 末尾 `+1`：保证任何词 IDF ≥ 1，常用词不被完全忽略

一句话：**词越稀有 → 比值越大 → log 后仍大 → 权重越高**。

### 4 · `to_vector` — 加权归一化

```python
def to_vector(tf, idf):
    vec = {word: freq * idf.get(word, 0.0) for word, freq in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {word: v / norm for word, v in vec.items()}
```

三步：TF × IDF 加权 → 算向量模长 → 每个分量除以模长。

**为什么归一化**：不归一化的话，长文档词多、数值天然大，检索就退化成「谁长选谁」。归一化后只保留各词的**相对占比**，比较的是向量方向——这就是余弦相似度。

`or 1.0` 是防除零惯用法：空向量时 norm=0，`0 or 1.0` 取 1.0。

### 5 · `retrieve` — 相似度排序

```python
def retrieve(query, docs, tf_list, idf, top_k=1):
    q_vec = to_vector(Counter(tokenize(query)), idf)
    scored = []
    for i, tf in enumerate(tf_list):
        d_vec = to_vector(tf, idf)
        similarity = sum(v * d_vec.get(word, 0.0)
                         for word, v in q_vec.items())   # 点积
        scored.append((similarity, i))
    scored.sort(reverse=True)
    return [(docs[i], score) for score, i in scored[:top_k] if score > 0]
```

- 点积 = 共同词的**加权共鸣**：共同词越多、权重越高，分数越高
- `get(word, 0.0)` 的默认值：文档里没有的词贡献 0，不报错
- `if score > 0` 过滤完全无关的文档（一个共同词都没有）

## 实证数据

问题「核心工作时间几点」的相似度：

| 文档 | 相似度 |
|---|---|
| 考勤制度 | 0.626 ✅ |
| 年假政策 | 0.091 |
| 差旅报销 | 0 |

## IDF 反例实验

`idf_ablation.py` 埋了一篇噪声文档（通篇堆砌「公司」「员工」这些常见字，但不回答任何问题）：

| 问题 | 正常 IDF | 去掉 IDF（全设为 1） | 涨幅 |
|---|---|---|---|
| 公司核心工作时间 | 0.297 | 0.525 | +77% |
| 公司年假天数 | 0.216 | 0.404 | +87% |
| 公司住宿费报销 | 0.195 | 0.374 | +91% |

噪声文档分数暴涨，正确答案文档几乎不变——**IDF 的作用就是压制常见词**。

## RAG 的长度限制

三层限制，别混淆：

1. **知识库本身**：几乎无限
2. **单次检索量**：`top_k` 自己控制，生产常用 3~5 篇
3. **上下文窗口**：32K tokens（硬上限），系统提示 + 历史 + 检索片段 + 问题共享

**两个坑**：

- `top_k` 不是越大越好——有用信息会被淹没（lost in the middle）
- 切块大小两难：太小切断语义，太大引入噪音。常见 500~1000 字符一块，重叠 100 字符

## 三个缺口

1. 单字分词太糙——「年假」和「年龄」混淆
2. 只匹配字面不懂语义——问「休假天数」，资料写「年假」，直接失效（**TF-IDF 的致命伤**）
3. 没有评估环节——靠肉眼看效果

下一步：[语义检索](05-语义检索.md) 用向量解决第 2 个缺口。

运行：

```bash
python code/rag_lab.py
python code/idf_ablation.py
```
