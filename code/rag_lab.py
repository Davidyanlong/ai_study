# -*- coding: utf-8 -*-
"""
RAG 动手实验：检索增强生成
只用 Python 标准库 + Ollama 的 HTTP API，零第三方依赖。

核心思想：模型不知道的答案，我们先从资料里检索出来，
再把「资料 + 问题」一起交给模型，并要求它只依据资料回答。
"""

import json
import math
import re
import urllib.request
from collections import Counter

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"

# -----------------------------------------------------------
# 知识库：一家虚构公司的内部制度。
# 这些信息模型训练时没见过，所以它裸问时一定会编造 —— 这正是我们要对比的。
# -----------------------------------------------------------
DOCS = [
    {
        "id": "D1",
        "title": "考勤制度",
        "text": "星海科技实行弹性工作制，上班时间可在9点到11点之间自由选择，对应下班时间为18点到20点。核心工作时间为13点到16点，此时间段所有员工必须在线，不得请假。每位员工每月享有3次免打卡机会，超出后每次迟到扣款50元。",
    },
    {
        "id": "D2",
        "title": "年假政策",
        "text": "员工入职满一年后享有15天带薪年假，此后每多工作一年年假增加1天，最多不超过20天。当年未休完的年假可结转至次年3月31日，逾期自动清零。申请年假需提前3个工作日提交审批。",
    },
    {
        "id": "D3",
        "title": "差旅报销标准",
        "text": "出差住宿费标准：一线城市每晚不超过800元，其他城市每晚不超过500元。市内交通打车单次上限100元，需提供行程单。餐费补贴为每人每天120元，无需发票。报销申请需在出差结束后30天内提交。",
    },
]


# -----------------------------------------------------------
# 一、极简中文分词：连续中文按单字切，英文数字按词切。
# 教学够用。生产环境请换 jieba 或真正的 embedding 模型。
# -----------------------------------------------------------
def tokenize(text):
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


def build_index(docs):
    """建立 TF-IDF 索引：返回每篇的词频和逆文档频率"""
    n = len(docs)
    tf_list = []
    df = Counter()
    for doc in docs:
        tokens = tokenize(doc["title"] + " " + doc["text"])
        tf = Counter(tokens)
        tf_list.append(tf)
        df.update(tf.keys())
    idf = {word: math.log((n + 1) / (count + 1)) + 1 for word, count in df.items()}
    return tf_list, idf


def to_vector(tf, idf):
    """转成归一化 TF-IDF 向量"""
    vec = {word: freq * idf.get(word, 0.0) for word, freq in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {word: v / norm for word, v in vec.items()}


def retrieve(query, docs, tf_list, idf, top_k=1):
    """检索与问题最相关的 top_k 篇文档"""
    q_vec = to_vector(Counter(tokenize(query)), idf)
    scored = []
    for i, tf in enumerate(tf_list):
        d_vec = to_vector(tf, idf)
        similarity = sum(v * d_vec.get(word, 0.0) for word, v in q_vec.items())
        scored.append((similarity, i))
    scored.sort(reverse=True)
    return [(docs[i], score) for score, i in scored[:top_k] if score > 0]


# -----------------------------------------------------------
# 二、调用 Ollama
# -----------------------------------------------------------
def ask(question, context=None):
    if context is None:
        prompt = question
    else:
        prompt = (
            "请只根据下面的资料回答问题。如果资料里没有相关信息，"
            "就明确回答「资料中没有提到」，不要用自己的知识补充，也不要编造。\n\n"
            "资料：\n" + context + "\n\n问题：" + question
        )
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]


def fmt(answer):
    return "\n".join("    " + line for line in answer.strip().splitlines())


def main():
    tf_list, idf = build_index(DOCS)
    print("=" * 62)
    print("RAG 实验：知识库是一家虚构公司的内部制度")
    print("这些内容模型从没见过，裸问时只能靠猜 —— 对比就很干净")
    print("=" * 62)

    questions = [
        "星海科技的核心工作时间是几点到几点？",
        "星海科技的年假最多能攒多少天？没休完的会怎样？",
        "星海科技出差去北京，住宿费最多能报多少？",
        "星海科技的CEO是谁？公司总部在哪？",  # 知识库里没有 -> 检验是否会老实说不知道
    ]

    for idx, question in enumerate(questions, 1):
        print("\n【问题 %d】%s" % (idx, question))

        print("\n  -- 裸问（无 RAG）--")
        print(fmt(ask(question)))

        hits = retrieve(question, DOCS, tf_list, idf, top_k=1)
        if hits:
            doc, score = hits[0]
            context = doc["title"] + "：" + doc["text"]
            print("\n  -- 检索命中：%s（相似度 %.3f）--" % (doc["title"], score))
        else:
            context = "（没有检索到相关资料）"
            print("\n  -- 检索未命中 --")

        print("\n  -- 带资料问（RAG）--")
        print(fmt(ask(question, context)))
        print("\n" + "-" * 62)

    print("\n观察重点：")
    print("  1. 前三个问题：裸问在瞎编，RAG 能准确引用资料里的数字。")
    print("  2. 第四个问题：资料里没有，RAG 应该老实说「资料中没有提到」。")
    print("     这个「知道自己不知道」就是幻觉被摁住的标志。")


if __name__ == "__main__":
    main()
