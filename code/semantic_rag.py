"""
语义检索实验：从"字面匹配"升级到"语义匹配"。

对比两套检索在同一批"同义但不同字"的问题上的表现：
  - TF-IDF：靠共同字，字面不同就抓瞎
  - 语义向量：把文本变成数字向量，意思相近就靠近

前置：先执行 ollama pull bge-m3
说明：2026-12-08 起课程默认向量模型改为 bge-m3（中文同义词能力更强）。
      想复现早期 nomic-embed-text 的失败案例：
        KB_EMBED_MODEL=nomic-embed-text python semantic_rag.py

用法：python semantic_rag.py
"""
import json
import math
import os
import urllib.request
from collections import Counter

import rag_lab

EMBED_MODEL = os.environ.get("KB_EMBED_MODEL", "bge-m3")
OLLAMA_URL = "http://localhost:11434"

# 知识库：沿用 rag_lab 的虚构公司制度
DOCS = rag_lab.DOCS

# 关键：这些问题用的是"同义词"，和文档里的字面对不上
# 比如问"休假"、文档写的是"年假"；问"出差"、文档写的是"差旅"
QUERIES = [
    "员工休假有多少天",          # 文档写"年假"
    "出差住宿的费用能给多少",     # 文档写"差旅住宿费"
    "每天几点开始上班",          # 文档写"核心工作时间"
]


def embed(text):
    """调用 Ollama 的 embedding 接口，把文本变成一串数字（向量）。"""
    payload = json.dumps({"model": EMBED_MODEL, "input": text}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL + "/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
    return data["embeddings"][0]


def cosine(a, b):
    """余弦相似度：两个向量方向越接近，值越接近 1。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


print("=" * 70)
print("语义检索实验：TF-IDF（字面） vs 向量（语义）")
print("=" * 70)
print("正在为知识库生成向量（初次运行稍慢）...")
print()

doc_vectors = []
for doc in DOCS:
    text = doc["title"] + " " + doc["text"]
    doc_vectors.append(embed(text))
print("文档向量就绪，维度:", len(doc_vectors[0]))
print()

# 建 TF-IDF 索引用于对比
tf_list, idf = rag_lab.build_index(DOCS)

for query in QUERIES:
    print("-" * 70)
    print("问题:", query)

    # 路线 1：TF-IDF 字面检索
    tf_hits = rag_lab.retrieve(query, DOCS, tf_list, idf, top_k=1)
    tf_top = tf_hits[0][0]["title"] if tf_hits else "无命中(分数0)"
    tf_score = round(tf_hits[0][1], 4) if tf_hits else 0
    print("  TF-IDF  : %-14s 相似度 %.4f" % (tf_top, tf_score))

    # 路线 2：语义向量检索
    q_vec = embed(query)
    scores = [cosine(q_vec, dv) for dv in doc_vectors]
    best = max(range(len(scores)), key=lambda i: scores[i])
    print("  语义向量: %-14s 相似度 %.4f" % (
        DOCS[best]["title"], scores[best]))

    print("  各家相似度:", "  ".join(
        "%s=%.3f" % (DOCS[i]["id"], scores[i]) for i in range(len(scores))))

print()
print("=" * 70)
print("观察要点")
print("=" * 70)
print("1. 问题用'休假/出差/上班'，文档写的是'年假/差旅/工作时间'。")
print("2. TF-IDF 靠共同字，字面不同时分数很低甚至检索不到。")
print("3. 语义向量把文本映射到同一个空间，意思相近就靠近，")
print("   即使一个字都不重样也能找对 —— 这就是现代 RAG 的主流做法。")
