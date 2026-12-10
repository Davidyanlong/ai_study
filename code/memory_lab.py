"""
阶段 12 · 记忆系统：工作记忆 + 情景记忆

回答一个问题：Agent 怎么「记住」？
  ① 工作记忆 —— 当前任务的草稿板，任务结束就清空
  ② 情景记忆 —— 历史经历长期存，向量检索 + 元数据过滤
  加上阶段 9 的技能包（程序记忆）、阶段 11 的知识库（语义记忆），四层齐了。

五个练习：
  1. 工作记忆草稿板：中间结果暂存、容量淘汰、任务结束清空
  2. 上下文压缩：长对话摘要，只留精华
  3. 情景记忆：向量存经历 + 元数据过滤
  4. 写入与遗忘：时间衰减、相似去重、冲突覆盖
  5. 接入 Harness：跨会话记住偏好，越用越懂你

运行：python memory_lab.py
前提：Ollama 在跑，有 qwen2.5:7b（问答）和 bge-m3（向量化）
零第三方依赖，仅标准库 + Ollama HTTP API。
"""
import json
import math
import os
import time
import urllib.request
from collections import defaultdict

# ------------------------------------------------------------
# 基础设置：和 kb_lab.py 用同一套 Ollama 接口
# ------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
CHAT_URL = OLLAMA_URL + "/api/chat"
GENERATE_URL = OLLAMA_URL + "/api/generate"
EMBED_URL = OLLAMA_URL + "/api/embed"
CHAT_MODEL = "qwen2.5:7b"
EMBED_MODEL = os.environ.get("KB_EMBED_MODEL", "bge-m3")


def _post(url, payload, timeout=180):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def chat(prompt, system=None, num_predict=200, temperature=0.2):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    data = _post(CHAT_URL, {
        "model": CHAT_MODEL, "messages": messages, "stream": False,
        "options": {"num_predict": num_predict, "temperature": temperature},
    })
    return data["message"]["content"]


def embed_one(text):
    data = _post(EMBED_URL, {"model": EMBED_MODEL, "input": text})
    return data["embeddings"][0]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def count_tokens(text):
    """用生成 1 个 token 换精确的输入 token 数（阶段 9 的技巧）。
    注意：必须用 /api/generate（它吃 prompt 参数），/api/chat 只吃 messages。"""
    data = _post(GENERATE_URL, {
        "model": CHAT_MODEL, "prompt": text, "stream": False,
        "options": {"num_predict": 1},
    })
    return data.get("prompt_eval_count", 0)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 练习 1 · 工作记忆：草稿板
# ============================================================

class WorkingMemory:
    """
    草稿板：当前任务的中间结果暂存于此。
    关键设计：容量有限（超了淘汰最早的）+ 任务结束清空。
    为什么——工具调用十几次，原始输出全塞进 messages 会污染上下文，
    模型注意力被稀释；草稿板只留精华，用的时候才渲染进 prompt。
    """

    def __init__(self, capacity=5):
        self.capacity = capacity
        self.items = []          # [{"key", "value", "t"}]

    def put(self, key, value):
        self.items.append({"key": key, "value": value, "t": time.time()})
        if len(self.items) > self.capacity:
            dropped = self.items.pop(0)
            print(f"    [草稿板满，淘汰最早一条：{dropped['key']}]")

    def render(self):
        return "\n".join(f"- {i['key']}: {i['value']}" for i in self.items)

    def clear(self):
        self.items.clear()


def demo_working_memory():
    section("练习 1 · 工作记忆：草稿板 vs 全塞上下文")

    wm = WorkingMemory(capacity=3)
    full_lines = []
    for i in range(1, 9):                       # 模拟 8 次工具调用
        line = f"工具{i}：查到第{i}条记录，数值={i * 13}，状态正常"
        full_lines.append(line)
        wm.put(f"工具{i}", f"第{i}条={i * 13}")
    full = "\n".join(full_lines)

    print("  8 次工具调用后，草稿板只留这些：")
    print("  " + wm.render().replace("\n", "\n  "))
    print(f"\n  全塞上下文：{count_tokens(full)} tokens")
    print(f"  草稿板精华：{count_tokens(wm.render())} tokens")
    print("  要点：草稿板不是省略号，是「只把结论带回上下文，过程留在执行侧」。")

    wm.clear()
    print(f"  任务结束 clear() → 草稿板剩 {len(wm.items)} 条（不污染下一个任务）")


# ============================================================
# 练习 2 · 上下文压缩
# ============================================================

def demo_compact():
    section("练习 2 · 上下文压缩：长对话只留精华")

    long_chat = [
        {"role": "user", "content": "我在学大模型，想从 Ollama 起步。"},
        {"role": "assistant", "content": "好。先确认显卡和内存，再 pull qwen2.5:7b。"},
        {"role": "user", "content": "我显卡是 RTX 3070 8GB，够吗？"},
        {"role": "assistant", "content": "够跑 7B，但显存常被占。训练微调就紧，推理没问题。"},
        {"role": "user", "content": "那我先装 Ollama。中文知识库要装什么向量模型？"},
        {"role": "assistant", "content": "bge-m3，中文强、1024 维、1.2GB，和 7B 能同驻。"},
        {"role": "user", "content": "nomic 呢？"},
        {"role": "assistant", "content": "它是英文为主，中文短句区分度很弱，实测同义词检索失效。"},
        {"role": "user", "content": "记住了。下次帮我写个 RAG。"},
    ]
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in long_chat)
    before = count_tokens(transcript)

    summary = chat(
        "把下面的对话压缩成 3 条要点，保留关键结论和待办，不要复述过程：\n\n" + transcript,
        num_predict=200,
    )
    after = count_tokens(summary)

    print(f"  原始对话：{before} tokens")
    saving = (1 - after / before) * 100 if before else 0
    print(f"  压缩摘要：{after} tokens（省 {saving:.0f}%）")
    print("  摘要内容：")
    print("  " + summary.strip().replace("\n", "\n  ")[:400])
    print("  要点：压缩是有损的——只留结论，细节丢了。所以重要事实要写进")
    print("        情景记忆，不能只靠对话摘要。")


# ============================================================
# 练习 3 · 情景记忆：向量存经历 + 元数据过滤
# ============================================================

class EpisodicMemory:
    """
    情景记忆：一条「经历」= 文本 + 元数据（谁、什么主题、何时、权重）+ 向量。
    和语义记忆（知识库）的区别：这里存的是「发生过什么」，不是「客观知识」。
    """

    def __init__(self):
        self.episodes = []

    def add(self, text, user="default", topic="general",
            ts=None, weight=1.0):
        ep = {
            "id": f"E{len(self.episodes) + 1:03d}",
            "text": text,
            "user": user,
            "topic": topic,
            "ts": ts if ts is not None else time.time(),
            "weight": weight,
            "vector": embed_one(text),
        }
        self.episodes.append(ep)
        return ep

    def search(self, query, top_k=3, user=None, topic=None):
        """向量相似度检索 + 元数据过滤（SQL 的 WHERE 在这里就是 if）。"""
        qv = embed_one(query)
        scored = []
        for ep in self.episodes:
            if user is not None and ep["user"] != user:
                continue
            if topic is not None and ep["topic"] != topic:
                continue
            scored.append((ep, cosine(qv, ep["vector"])))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


def demo_episodic():
    section("练习 3 · 情景记忆：向量存经历 + 元数据过滤")

    mem = EpisodicMemory()
    mem.add("用户 alice 要求回答简洁，别超过两句话", user="alice", topic="style")
    mem.add("用户 alice 在 RTX 3070 8GB 上做本地推理", user="alice", topic="hardware")
    mem.add("用户 bob 喜欢详细解释，爱看源码对照", user="bob", topic="style")
    mem.add("用户 alice 说中文知识库默认用 bge-m3", user="alice", topic="project")
    print(f"  存入 {len(mem.episodes)} 条经历（每条带 user/topic 元数据）")

    q = "这个用户喜欢什么样的回答风格？"
    print(f"\n  问题：{q}")
    print("  -- 不加过滤（alice 和 bob 都可能被召回）--")
    for ep, s in mem.search(q, top_k=3):
        print(f"    {s:.3f}  [{ep['user']}/{ep['topic']}] {ep['text']}")

    print("  -- 加元数据过滤 user=alice --")
    for ep, s in mem.search(q, top_k=3, user="alice"):
        print(f"    {s:.3f}  [{ep['user']}/{ep['topic']}] {ep['text']}")

    print("\n  要点：向量负责「意思相近」，元数据负责「范围对不对」。")
    print("        少了过滤，别人的偏好会串到 alice 身上——这是多用户 Agent 的隐私底线。")


# ============================================================
# 练习 4 · 写入与遗忘
# ============================================================

def decay(ep, now, half_life_days=14):
    """时间衰减：每过 half_life 天，权重减半。"""
    age_days = (now - ep["ts"]) / 86400
    return ep["weight"] * (0.5 ** (age_days / half_life_days))


def demo_forgetting():
    section("练习 4 · 记忆写入与遗忘：衰减 / 去重 / 冲突")

    now = time.time()
    mem = EpisodicMemory()
    old = mem.add("alice 喜欢详细回答", user="alice", topic="style",
                  ts=now - 60 * 86400)                     # 60 天前
    recent = mem.add("alice 喜欢一句话回答", user="alice", topic="style",
                     ts=now)                              # 今天

    print("  ① 时间衰减（半衰期 14 天）")
    for ep in (old, recent):
        age = (now - ep["ts"]) / 86400
        print(f"    {ep['id']} 年龄 {age:>5.0f} 天 → 有效权重 {decay(ep, now):.3f}")
    print("    老记忆权重趋近 0，自然沉底——这就是「遗忘」，不用真删。")

    print("\n  ② 相似去重（同一段意思，阈值 0.92 视为重复）")
    a = mem.episodes[1]["vector"]
    b = embed_one("alice 爱一句话回答")
    sim = cosine(a, b)
    THRESH = 0.92
    verdict = "判定：重复，不新增（只更新时间和权重）" if sim > THRESH \
        else "判定：不重复，作为新经历存入"
    print(f"    「一句话回答」vs「爱一句话回答」相似度 {sim:.3f}（阈值 {THRESH}）")
    print(f"    {verdict}")
    print("    阈值要自己标定：太高漏掉同义反复，太低误删不同经历。")
    print("    这正是昨天选型实验的延续——别拍脑袋定数，拿真实句子测。")

    print("\n  ③ 冲突覆盖（同 user + 同 topic，新记忆覆盖旧的）")
    print(f"    旧：{old['text']}")
    print(f"    新：{recent['text']}")
    print("    两者同属 alice/style，且互相矛盾。写入时按时间取新，")
    print("    旧条目降权归档——否则检索时会同时捞到两条相反偏好。")

    print("\n  为什么记忆需要遗忘：① 存储有限 ② 检索噪音 ③ 过时信息比没信息更危险。")


# ============================================================
# 练习 5 · 接入 Harness：跨会话记住偏好
# ============================================================

def demo_cross_session():
    section("练习 5 · 接入 Harness：跨会话记住用户偏好")

    mem = EpisodicMemory()
    question = "介绍一下 RAG 是什么"

    print("  [会话 1] 用户：别给我长篇大论，一句话说完。")
    mem.add("用户 alice 要求：回答一句话，不要长篇大论",
            user="alice", topic="style")
    print("  → 写入情景记忆")

    # 会话 2：全新会话，模型本来不认识 alice
    hits = mem.search("回答风格", top_k=1, user="alice", topic="style")
    pref = hits[0][0]["text"] if hits else ""
    system_with = "你是助手。" + (f"\n\n【已知的用户偏好】{pref}" if pref else "")

    ans_without = chat(question, system="你是助手。", num_predict=120)
    ans_with = chat(question, system=system_with, num_predict=120)

    print(f"\n  [会话 2] 问：{question}")
    print(f"  检索到的记忆：{pref}")
    print("\n  -- 没有记忆（新会话）--")
    print("  " + ans_without.strip().replace("\n", "\n  ")[:260])
    print("\n  -- 带上记忆 --")
    print("  " + ans_with.strip().replace("\n", "\n  ")[:260])
    print(f"\n  有记忆的回答 {len(ans_with)} 字，无记忆 {len(ans_without)} 字。")
    print("  要点：这就是「越用越懂你」的全部秘密——不是模型变聪明了，")
    print("        是 Harness 每次把记住的偏好塞进了 system。")


def main():
    print("聊天模型：", CHAT_MODEL)
    print("向量模型：", EMBED_MODEL)
    print("今天的主线：工作记忆（草稿板）→ 上下文压缩 → 情景记忆 → 遗忘 → 接入 Harness")
    demo_working_memory()
    demo_compact()
    demo_episodic()
    demo_forgetting()
    demo_cross_session()
    section("完成 · 四层记忆回顾")
    print("  程序记忆（技能包）→ 会什么      阶段 9")
    print("  语义记忆（知识库）→ 知道什么    阶段 11")
    print("  工作记忆（草稿板）→ 正在干嘛    今天")
    print("  情景记忆（经历库）→ 做过什么    今天")
    print("  一句话：RAG 答「不知道」，记忆答「记不住」。")


if __name__ == "__main__":
    main()
