"""
中文 embedding 模型选型实测：别听推荐，看数据
============================================================
阶段 11 发现 nomic-embed-text 对中文短句区分度极差（"休假→年假"失效），
课程默认向量模型因此从 nomic-embed-text 换成了 bge-m3。
这个脚本保留 nomic 作历史对照，用同一批中文同义词问题横向对比多个模型：

  ① 正确答案的排名（top1 命中率）
  ② 分数区间宽度 = max - min（区分度，太窄说明模型"看啥都差不多"）

用法：
  python embed_benchmark.py                      # 对比本地已有的模型
  ollama pull qwen3-embedding:0.6b               # 想加第三个模型时

只依赖 Python 标准库 + Ollama HTTP API。
"""

import json
import math
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import kb_lab

OLLAMA_URL = "http://localhost:11434"
# 课程默认模型排第一，nomic-embed-text 保留作历史对照
DEFAULT_MODEL = "bge-m3"
MODELS = ["bge-m3", "nomic-embed-text", "qwen3-embedding:0.6b"]

# (问题, 正确答案所在的文档 id)
# 故意用文档里没出现的同义词，逼模型做语义匹配而不是字面匹配
CASES = [
    ("员工休假有多少天", "D2"),        # 文档写「年假」
    ("出差住宿的费用能给多少", "D3"),  # 文档写「差旅报销」
    ("每天几点开始上班", "D1"),        # 文档写「核心工作时间」
    ("工资有异议几天内提", "HB"),      # 文档写「薪酬发放」
]

DOCS = [kb_lab.LONG_DOC] + kb_lab.SHORT_DOCS


def installed_models():
    with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=30) as resp:
        data = json.load(resp)
    # /api/tags 返回的名字可能带 :latest，两种形式都收进来
    names = set()
    for m in data.get("models", []):
        name = m["name"]
        names.add(name)
        names.add(name.split(":")[0])
        if name.endswith(":latest"):
            names.add(name[:-len(":latest")])
    return names


def embed_batch(model, texts):
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL + "/api/embed", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def evaluate(model):
    """返回 (命中数, 平均分差, 维度, 明细)。"""
    # 每个模型独立建索引——维度不同，向量绝不能混用
    kb = kb_lab.KnowledgeBase(DOCS, chunk_size=140, overlap=30)
    for doc in DOCS:
        for i, part in enumerate(kb_lab.chunk_text(doc["text"], 140, 30)):
            kb.chunks.append({"id": f"{doc['id']}#c{i}", "doc_id": doc["id"],
                              "title": doc["title"], "text": part})
    texts = [c["title"] + "：" + c["text"] for c in kb.chunks]
    doc_vecs = embed_batch(model, texts)

    hits, spreads, details = 0, [], []
    for question, expected in CASES:
        qv = embed_batch(model, [question])[0]
        scored = [(c["doc_id"], cosine(qv, v))
                  for c, v in zip(kb.chunks, doc_vecs)]
        scored.sort(key=lambda x: -x[1])
        # 按文档去重，取每篇的最高分，看正确答案排第几
        seen, ranked_docs = set(), []
        for doc_id, s in scored:
            if doc_id not in seen:
                seen.add(doc_id)
                ranked_docs.append((doc_id, s))
        rank = next((i + 1 for i, (d, _) in enumerate(ranked_docs)
                     if d == expected), None)
        top1 = ranked_docs[0][0]
        spread = ranked_docs[0][1] - ranked_docs[-1][1]
        spreads.append(spread)
        if top1 == expected:
            hits += 1
        details.append((question, expected, top1, rank, spread,
                        ranked_docs[0][1], ranked_docs[-1][1]))
    return hits, sum(spreads) / len(spreads), len(doc_vecs[0]), details


def main():
    print("=" * 78)
    print("中文 embedding 模型实测 · 同义词检索（文档用不同措辞）")
    print("=" * 78)
    print(f"知识库 {len(DOCS)} 篇文档，{len(CASES)} 个同义词问题")
    print("指标：top1 命中数 / 分数区间宽度（越大=区分度越好）\n")

    try:
        available = installed_models()
    except Exception as e:
        print("无法连接 Ollama:", e)
        return

    results = []
    for model in MODELS:
        if model not in available:
            print(f"[跳过] {model} 未安装 → ollama pull {model}")
            continue
        tag = " [课程默认]" if model == DEFAULT_MODEL else ""
        print(f"[测试中] {model}{tag} ...", flush=True)
        try:
            hits, spread, dim, details = evaluate(model)
        except Exception as e:
            print(f"  失败: {e}")
            continue
        results.append((model, hits, spread, dim, details))
        print(f"  top1 命中 {hits}/{len(CASES)}   平均分差 {spread:.4f}   维度 {dim}")
        for q, exp, top1, rank, sp, hi, lo in details:
            flag = "OK" if top1 == exp else "X "
            print(f"    {flag} {q:<22} 期望={exp} top1={top1} "
                  f"正确块排名={rank} 分数 {hi:.3f}~{lo:.3f} 差={sp:.3f}")
        print()

    print("=" * 78)
    if len(results) >= 2:
        print("结论：")
        for model, hits, spread, dim, _ in results:
            tag = " ← 课程默认" if model == DEFAULT_MODEL else ""
            print(f"  {model:<28} 命中 {hits}/{len(CASES)}  区分度 {spread:.4f}{tag}")
        print("\n  区分度窄（如 0.0x）意味着模型把不同文档都映射得差不多，")
        print("  此时 top1 命中带有运气成分，不能说明模型真的懂中文。")
    else:
        print("只测到 1 个模型。装一个中文模型再跑，对比才有意义：")
        print("  ollama pull bge-m3")
    print("=" * 78)


if __name__ == "__main__":
    main()
