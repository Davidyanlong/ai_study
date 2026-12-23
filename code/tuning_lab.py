"""阶段 15 · 调参实验（推理层参数对照）

用法：
    python code/tuning_lab.py            # 跑全部 5 个练习
    python code/tuning_lab.py --only 1,3 # 只跑指定练习

原则：一次只改一个变量；所有结论由实测数据打印，不写死「模型一定会怎样」。
依赖：本机 Ollama + qwen2.5:7b（可用环境变量 TUNING_MODEL 替换）。
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_dotenv(path):
    """极简 .env 解析器：一行一个 KEY=VALUE，# 开头是注释，零第三方依赖。"""
    data = {}
    if not os.path.exists(path):
        return data
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def find_env_file():
    """从脚本目录向上找 .env，兼容从 code/ 子目录运行。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(3):
        candidate = os.path.join(here, ".env")
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return None


ENV_FILE = find_env_file()
ENV = load_dotenv(ENV_FILE) if ENV_FILE else {}

# 优先级：进程环境变量 > .env > 默认值
MODEL = os.environ.get("TUNING_MODEL") or ENV.get("TUNING_MODEL") or "qwen2.5:7b"
MODEL_SOURCE = (
    "进程环境变量" if os.environ.get("TUNING_MODEL")
    else ".env" if ENV.get("TUNING_MODEL")
    else "默认值"
)
OLLAMA = (os.environ.get("OLLAMA_URL") or ENV.get("OLLAMA_URL")
          or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"


# ---------------------------------------------------------------- 基础工具
def call(prompt, options=None, system=None, model=None):
    """调一次 /api/chat，返回 (文本, 元信息)。"""
    model = model or MODEL
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options or {},
    }
    req = urllib.request.Request(
        OLLAMA,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from e
    return data["message"]["content"], {
        "秒": round(time.time() - t0, 2),
        "输入token": data.get("prompt_eval_count", 0),
        "输出token": data.get("eval_count", 0),
        "options": options or {},
    }


def softmax(xs):
    """数值稳定版 softmax：先减最大值防 exp 溢出。"""
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def ngram_repeat_ratio(text, n=4):
    """统计 n-gram 重复率：重复出现的 n-gram 数 / 总 n-gram 数（0~1）。"""
    units = [c for c in text if not c.isspace()]
    grams = ["".join(units[i : i + n]) for i in range(max(0, len(units) - n + 1))]
    if not grams:
        return 0.0
    seen, dup = set(), 0
    for g in grams:
        if g in seen:
            dup += 1
        seen.add(g)
    return round(dup / len(grams), 3)


def title(num, text):
    print("\n" + "=" * 72)
    print(f"练习 {num} · {text}")
    print("=" * 72)


# ---------------------------------------------------------------- 数学直觉
def show_math():
    title("0", "softmax(logits / T)：参数到底改了什么（纯数学，不调模型）")
    logits = [2.0, 1.0, 0.1]
    print("固定 logits =", logits, "，只改温度 T：\n")
    print(f"{'T':>5} | {'logits/T':^32} | {'概率分布 (保留3位)':^30} | 最高概率")
    print("-" * 82)
    for t in [0.3, 0.7, 1.0, 1.5, 2.0]:
        scaled = [round(x / t, 3) for x in logits]
        probs = softmax([x / t for x in logits])
        print(
            f"{t:>5.1f} | {str(scaled):^32} | "
            f"{str([round(p, 3) for p in probs]):^30} | {max(probs):.3f}"
        )
    print("\n读表：T 越小分布越尖（几乎必选最高分）；T 越大分布越平（低分词也有机会）。")
    print("注意：T 不改变模型的知识，只改变「从同一份概率分布里怎么抽签」。")


# ---------------------------------------------------------------- 练习 1
def exercise1():
    title(1, "temperature：同一提示词，5 组温度对照")
    prompt = "用一句有画面感的话形容「深夜的便利店」。不要解释，只给一句话。"
    opts = {"num_predict": 90}
    results = []
    for t in [0.0, 0.3, 0.7, 1.0, 1.5]:
        o = {**opts, "temperature": t}
        text, meta = call(prompt, o)
        results.append((t, text.strip()))
        print(f"\n[temperature={t}] {meta['秒']}s / {meta['输出token']} tok")
        print("  " + text.strip().replace("\n", "\n  "))
    uniq = len({r[1] for r in results})
    print(f"\n实测：5 组输出中不同文本 {uniq} 组（temperature 只影响抽样，不影响事实）。")
    print("观察：低温是否更稳定？高温是否更有意外感？有没有出现跑偏或重复？")


# ---------------------------------------------------------------- 练习 2
def exercise2():
    title(2, "top_p / top_k：截断采样空间，与 temperature 的差别")
    prompt = "给「远程办公」想一个不太常见的优点，一句话。"
    base = {"num_predict": 80, "temperature": 0.8}

    print("\n--- A. 固定 temperature=0.8，只改 top_p（核采样：累计概率达到 p 就截断）---")
    for p in [0.1, 0.5, 0.9, 1.0]:
        text, meta = call(prompt, {**base, "top_p": p})
        print(f"[top_p={p}] {meta['输出token']} tok | {text.strip()}")

    print("\n--- B. 固定 temperature=0.8，只改 top_k（只保留概率最高的 k 个候选）---")
    for k in [5, 20, 40]:
        text, meta = call(prompt, {**base, "top_k": k})
        print(f"[top_k={k}] {meta['输出token']} tok | {text.strip()}")

    print("\n对比：temperature 是「压平/锐化整条分布」，top_p/top_k 是「直接砍掉尾部候选」。")
    print("经验：一般只调 temperature 或 top_p 其中一个，不要两个一起猛调。")


# ---------------------------------------------------------------- 练习 3
def exercise3():
    title(3, "seed：可复现性，以及「固定种子 ≠ 固定答案」")
    prompt = "列出 3 个适合独自旅行的小城，只写城市名，用逗号分隔。"
    opts = {"num_predict": 40, "temperature": 0.8, "seed": 42}

    a, _ = call(prompt, opts)
    b, _ = call(prompt, opts)
    c, _ = call(prompt, {**opts, "seed": 99})
    print(f"[seed=42 第1次] {a.strip()}")
    print(f"[seed=42 第2次] {b.strip()}")
    print(f"[seed=99      ] {c.strip()}")
    print(f"\n同 seed 完全一致？{a.strip() == b.strip()} ｜ 换 seed 有变化？{b.strip() != c.strip()}")

    # 边界：同样的 seed，换个提示词/参数，答案当然会变
    d, _ = call(prompt, {**opts, "temperature": 0.0})
    print(f"[seed=42 但温度改0] {d.strip()}")
    print("\n结论：seed 只固定「同一模型 + 同一提示 + 同一参数」的抽样序列；")
    print("它不固定知识，也不保证跨版本/跨模型/并发请求下一致。生产要稳定输出，优先 temperature=0。")


# ---------------------------------------------------------------- 练习 4
def exercise4():
    title(4, "repeat_penalty：用车轱辘话客观量化重复")
    # 故意给一个容易触发循环复述的提示（低温度 + 长输出）
    prompt = "用「因为……所以……」的句式，连续解释 8 遍「为什么要备份数据」，每遍都要写完整。"
    print("（提示：重复率用程序统计 4-gram 重复比例，不靠肉眼判断）\n")
    for rp in [1.0, 1.3, 1.8]:
        text, meta = call(prompt, {
            "temperature": 0.9, "top_p": 0.95,
            "repeat_penalty": rp, "repeat_last_n": 64,
            "num_predict": 220,
        })
        ratio = ngram_repeat_ratio(text, 4)
        print(f"[repeat_penalty={rp}] 4-gram重复率={ratio:.3f} / {meta['输出token']} tok / {meta['秒']}s")
        print("  " + text.strip().replace("\n", " ")[:220] + ("..." if len(text.strip()) > 220 else ""))
    print("\n观察：惩罚调太高会怎样？（可能开始硬凑同义词、语义跑偏）")


# ---------------------------------------------------------------- 练习 5
def exercise5():
    title(5, "提示词 vs 参数：出问题先改哪一层")
    prompt = "Python 里怎么把列表去重？只回答方法名，不要解释。"
    print("场景：用户要「只答方法名」，但模型可能啰嗦一大段。\n")

    print("--- A. 参数不动，只改提示词 ---")
    weak = call(prompt, {"temperature": 0.7, "num_predict": 100})[0].strip()
    strong = call(
        "只输出一个 Python 内置方法名，不要任何解释、标点或代码块。问题：列表去重用什么方法？",
        {"temperature": 0.7, "num_predict": 100},
    )[0].strip()
    print(f"[原提示] {weak.replace(chr(10), ' ')[:160]}")
    print(f"[收紧后] {strong.replace(chr(10), ' ')[:160]}")

    print("\n--- B. 提示词不动，只把 temperature 压到 0 ---")
    t0 = call(prompt, {"temperature": 0.0, "num_predict": 100})[0].strip()
    print(f"[temp=0] {t0.replace(chr(10), ' ')[:160]}")

    print("\n判断标准：")
    print("  · 格式/内容不对 → 先改提示词（约束的是「说什么」）")
    print("  · 提示已足够清楚，但仍随机飘 → 再调参数（约束的是「怎么抽」）")
    print("参数救不了模糊的提示词；提示词写好了，多数场景默认 temperature 0.2~0.7 就够。")


# ---------------------------------------------------------------- 入口
def main():
    global MODEL, MODEL_SOURCE
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="只跑指定练习，逗号分隔，如 1,3；0 表示只看数学")
    ap.add_argument("--model", help="临时覆盖模型，优先级最高")
    args = ap.parse_args()
    if args.model:
        MODEL, MODEL_SOURCE = args.model, "命令行 --model"
    selected = set(args.only.split(",")) if args.only else {"0", "1", "2", "3", "4", "5"}

    print(f"模型：{MODEL}（来源：{MODEL_SOURCE}）｜ 服务：{OLLAMA}")
    if ENV_FILE:
        print(f"读取配置：{ENV_FILE}")
    if "0" in selected:
        show_math()
    for num, fn in [(1, exercise1), (2, exercise2), (3, exercise3),
                    (4, exercise4), (5, exercise5)]:
        if str(num) in selected:
            fn()
    print("\n" + "=" * 72)
    print("全部完成。把输出贴回来，我们一起复盘并写进 docs/15-调参实验.md")
    print("=" * 72)


if __name__ == "__main__":
    main()
