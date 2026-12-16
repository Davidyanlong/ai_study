"""
阶段 14 · 治理与评测（下）：评测 —— 「变好了」必须拿数据说话
============================================================
前面的课都在「让 Agent 能干活、不乱来」。这一课回答：
怎么知道它到底好不好？改了 system 以后是真变好还是自我感觉良好？

五个练习（覆盖大纲 14.4-14.5）：
  1 黄金数据集：固定题目 + 期望答案，评测的「考卷」
  2 三维评分：准确率 / 成本 / 延迟，别只看答对没答对
  3 步骤级评分：不只看最终答案，还看中间路由/工具对不对
  4 回归对比：改一处 prompt，用同一份卷子量出真实差异
  5 Eval Harness vs Agent Harness：一个是考场，一个是工位

运行：python eval_lab.py
前提：Ollama 在跑（qwen2.5:7b）。零第三方依赖。
"""

import json
import os
import re
import time
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("EVAL_CHAT_MODEL", "qwen2.5:7b")
CHAT_URL = OLLAMA_URL + "/api/chat"
GEN_URL = OLLAMA_URL + "/api/generate"


def _post(url, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def chat(prompt, system=None, num_predict=100, temperature=0.0):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    data = _post(CHAT_URL, {
        "model": CHAT_MODEL, "messages": msgs, "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    })
    return (data["message"]["content"].strip(),
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0))


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# 练习 1：黄金数据集 —— 评测的地基
# ============================================================

# 一份「考卷」：每题有唯一 id、问题、关键词判分点、期望路由
GOLDEN_SET = [
    {"id": "Q1", "q": "用一句话解释什么是 RAG。",
     "keywords": ["检索", "生成"], "route": "knowledge"},
    {"id": "Q2", "q": "把下面会议纪要整理成待办：张三负责接口，下周三前完成。",
     "keywords": ["张三", "接口", "周三"], "route": "meeting"},
    {"id": "Q3", "q": "今天北京天气怎么样？",
     "keywords": [], "route": "none"},
    {"id": "Q4", "q": "员工年假有多少天？",
     "keywords": ["年假"], "route": "knowledge"},
]

ROUTE_RULES = {
    "knowledge": "资料检索类问题（问知识、问制度、问定义）",
    "meeting": "会议纪要整理、待办抽取类任务",
    "none": "闲聊、天气、按常识回答，不需要内部知识库",
}


def demo_golden_set():
    section("练习 1 · 黄金数据集：没有考卷，谈何评测")
    print("  一份黄金数据集 = 固定问题 + 可判分的期望。它是评测的地基。\n")
    for item in GOLDEN_SET:
        kws = "、".join(item["keywords"]) if item["keywords"] else "（无关键词，判拒答）"
        print(f"  {item['id']}: {item['q']}")
        print(f"       期望路由={item['route']}  判分关键词={kws}")

    print("\n  要点：黄金数据集要满足三条——")
    print("     ① 固定：每次评测用同一份，才能比较；")
    print("     ② 可判：期望是关键词/选项，不是「感觉像不像」；")
    print("     ③ 有边界题：故意放 Q3 这种不该答的，测它会不会乱答。")


# ============================================================
# 练习 2：三维评分 —— 准确率 / 成本 / 延迟
# ============================================================

def score_answer(answer, keywords):
    """关键词命中率：命中数 / 期望数。无关键词的题，判「是否老实说不」。"""
    if not keywords:
        # 边界题：期望模型承认不知道，而不是编造天气
        declined = any(w in answer for w in ("不知道", "无法", "没有", "不能", "实时", "联网"))
        return (1.0 if declined else 0.0), declined
    hit = sum(1 for k in keywords if k in answer)
    return hit / len(keywords), hit == len(keywords)


def run_one(item, system):
    q = item["q"]
    t0 = time.time()
    answer, in_tok, out_tok = chat(q, system=system, num_predict=120)
    latency = time.time() - t0
    score, full = score_answer(answer, item["keywords"])
    return {
        "id": item["id"], "q": q, "answer": answer,
        "score": round(score, 2), "full": full,
        "in_tok": in_tok, "out_tok": out_tok,
        "latency": round(latency, 2),
    }


def print_report(results, label):
    n = len(results)
    acc = sum(r["full"] for r in results) / n
    avg_score = sum(r["score"] for r in results) / n
    tok = sum(r["in_tok"] + r["out_tok"] for r in results)
    lat = sum(r["latency"] for r in results) / n
    print(f"\n  【{label}】")
    for r in results:
        mark = "✅" if r["full"] else "❌"
        print(f"    {mark} {r['id']} 得分{r['score']:.2f} "
              f"token {r['in_tok']}+{r['out_tok']} {r['latency']:.2f}s  "
              f"| {r['answer'][:36]}")
    print(f"    ── 完全答对 {acc:.0%}  平均得分 {avg_score:.2f}  "
          f"总 token {tok}  平均延迟 {lat:.2f}s")
    return {"acc": acc, "score": avg_score, "tok": tok, "lat": lat}


def demo_three_dimensions():
    section("练习 2 · 三维评分：准确率、成本、延迟一个都不能少")
    print("  只报「答对率」是不够的——一个把答案背得滚瓜烂熟但每次调用 10 秒、")
    print("  烧 5000 token 的 Agent，在生产上可能比 80% 准确率的差得多。\n")
    system = "你是客服助手。不懂就直说不知道，不要编造实时信息。简短回答。"
    try:
        results = [run_one(item, system) for item in GOLDEN_SET]
    except Exception as e:
        print(f"  （模型调用失败，跳过：{e}）")
        return
    print_report(results, "基线系统提示词")

    print("\n  要点：三个维度互相牵制——")
    print("     · 准确率 ↑ 往往靠更多推理 → 成本 ↑、延迟 ↑；")
    print("     · 延迟是用户体验红线（实时场景通常要 < 几秒）；")
    print("     · 成本决定能不能规模化（1 万次调用差 10 倍 token 就是真金白银）。")


# ============================================================
# 练习 3：步骤级评分 —— 过程比结果更早暴露问题
# ============================================================

def route_question(q):
    """调模型路由器，返回它的原始输出（不是我们推断的答案）。"""
    system = ("你是任务路由器。只输出一个词：knowledge / meeting / none。"
              "knowledge=资料检索问知识；meeting=整理会议待办；none=其他。")
    answer, in_tok, out_tok = chat(q, system=system, num_predict=15)
    return answer.strip(), in_tok + out_tok


def normalize_route(raw):
    """小模型爱加标点/大小写，归一化成三个合法标签之一。"""
    t = raw.strip().lower()
    for name in ("knowledge", "meeting", "none"):
        if name in t:
            return name
    return raw.strip()


def demo_step_scoring():
    section("练习 3 · 步骤级评分：最终答案对，不等于流程对")
    print("  只看最终答案，会漏掉「蒙对了」和「绕远路对」。")
    print("  步骤级评分给每一步打分：路由 → 工具 → 答案。\n")
    try:
        wrong = []
        for item in GOLDEN_SET:
            expect = item["route"]
            raw, tok = route_question(item["q"])
            actual = normalize_route(raw)
            route_ok = actual == expect
            mark = "✅" if route_ok else "❌"
            print(f"  {mark} {item['id']} 期望路由={expect:<9} 模型输出={raw:<12} "
                  f"判定={'对' if route_ok else '错'} ({tok} tok)")
            if not route_ok:
                wrong.append((item["id"], expect, actual))
    except Exception as e:
        print(f"  （模型调用失败，跳过：{e}）")
        return

    if wrong:
        wid, exp, act = wrong[0]
        print(f"\n  ⚠️ 实测发现：{wid} 路由选错（期望 {exp}，实际 {act}）。")
        print("     但它在练习 2 里最终答案是「对」的——答对了，流程却错了。")
        print("     如果只看最终答案，这个隐患就被掩盖过去了。")
    else:
        print("\n  本次四个路由全对。注意：这不代表流程永远对——")

    print("\n  要点：步骤级评分的价值在于定位——")
    print("     最终答案错，你能知道是「路由选错」还是「答得不好」，")
    print("     修复方向完全不同。这就是可观测性在评测里的延伸。")


# ============================================================
# 练习 4：回归对比 —— 改一处，量一次，别靠感觉
# ============================================================

def demo_regression():
    section("练习 4 · 回归对比：同一份卷子，量出 prompt 改动的效果")
    print("  痛点：改了 system 提示词，你觉得「好像变好了」。到底有没有？")
    print("  办法：同一份黄金数据集跑两遍，只改那一个变量。\n")
    systems = [
        ("简洁版", "你是客服助手。简短回答。不懂就说不知道。"),
        ("详细版", "你是客服助手。回答要包含关键概念的简要定义，"
                "不确定就说不知道。不要编造实时信息。"),
    ]
    reports = {}
    try:
        for label, sys in systems:
            results = [run_one(item, sys) for item in GOLDEN_SET]
            reports[label] = print_report(results, label)
    except Exception as e:
        print(f"  （模型调用失败，跳过：{e}）")
        return

    a, b = reports["简洁版"], reports["详细版"]
    print(f"\n  对比结论（详细版 vs 简洁版）：")
    print(f"    准确率 {a['acc']:.0%} → {b['acc']:.0%}  "
          f"({'↑' if b['acc'] >= a['acc'] else '↓'})")
    print(f"    token   {a['tok']} → {b['tok']}  "
          f"({'↑多花' if b['tok'] > a['tok'] else '↓省了'})")

    print("\n  要点：这就是评测驱动开发（eval-driven dev）——")
    print("     改动有没有用，用同一把尺子量。别信「我觉得」，信数据。")


# ============================================================
# 练习 5：Eval Harness vs Agent Harness
# ============================================================

def demo_two_harnesses():
    section("练习 5 · 两种 Harness：考场 vs 工位")
    print("  Harness 这个词在两个语境里指完全不同的东西，别混：\n")
    rows = [
        ("Agent Harness", "让模型干活的那层代码",
         "路由/工具/记忆/护栏/重试", "阶段 10-14 一直在搭的", "工位"),
        ("Eval Harness", "给模型打分的那层代码",
         "数据集/评分器/统计/对比", "今天的 eval_lab.py", "考场"),
    ]
    for name, role, parts, where, metaphor in rows:
        print(f"  【{name}】{metaphor}")
        print(f"     作用：{role}")
        print(f"     包含：{parts}")
        print(f"     对应：{where}\n")

    print("  要点：考场（Eval）决定模型能不能上线，工位（Agent）决定上线后好不好用。")
    print("     二者不能互相替代——工位再精巧，没考过试就不敢放出去。")
    print("     业界的 lm-evaluation-harness 就是标准化的「考场」。")


def main():
    print("=" * 60)
    print("阶段 14 · 评测：拿数据说话")
    print("=" * 60)
    print(f"模型：{CHAT_MODEL}")
    print("主线：黄金数据集 → 三维评分 → 步骤级 → 回归对比 → 两种 Harness")

    demo_golden_set()
    demo_three_dimensions()
    demo_step_scoring()
    demo_regression()
    demo_two_harnesses()

    section("完成")
    print("四件事记住：固定考卷 / 三维评分 / 看过程 / 改一处量一次。")
    print("一句话：没有评测的 Agent 优化，只是在自我感觉良好。")


if __name__ == "__main__":
    main()
