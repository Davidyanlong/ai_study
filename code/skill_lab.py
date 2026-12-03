"""
阶段 9 · Skill 技能包实验
============================================================
纯标准库实现，不装任何 SDK：
  1. 手写 SKILL.md 解析器（YAML frontmatter + Markdown 正文）
  2. SkillRegistry —— 三层渐进式披露加载器
  3. 接 qwen2.5:7b 验证「先看目录 → 选中 → 按需加载正文 → 按需加载资源」

运行：python skill_lab.py
前提：Ollama 服务在跑，且有 qwen2.5:7b
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

# 中文 Windows 终端保护：让输出统一走 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent

def _find_skills_dir():
    """从脚本位置和当前目录依次找 skills，兼容「根目录」和「code/」两种布局。"""
    candidates = [
        BASE_DIR / "skills",
        BASE_DIR.parent / "skills",
        Path.cwd() / "skills",
        Path.cwd().parent / "skills",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]  # 找不到时沿用首个候选，报错信息保持一致

SKILLS_DIR = _find_skills_dir()
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:7b"


# ============================================================
# 第一部分：Ollama 调用（沿用前面学过的 HTTP API）
# ============================================================

def chat(prompt, system=None):
    """调用 qwen2.5 聊天接口"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},   # 实验要可复现，关掉随机性
    }
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"]


def count_tokens(text):
    """用 Ollama 的 prompt_eval_count 精确算 token 数（生成 1 个 token 就停）"""
    payload = {
        "model": MODEL,
        "prompt": text,
        "stream": False,
        "options": {"num_predict": 1},
    }
    req = urllib.request.Request(
        OLLAMA_URL + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("prompt_eval_count", 0)


# ============================================================
# 第二部分：手写 SKILL.md 解析器
# ============================================================

def parse_skill_md(path):
    """
    解析 SKILL.md：
      ---                  ← 起始标记（必须在第一行）
      name: xxx
      description: xxx
      ---                  ← 结束标记
      # 正文...
    返回 (meta: dict, body: str)
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = text.splitlines()

    if not lines or lines[0].strip() != "---":
        # 没有 frontmatter：整个文件当正文，元数据用目录名兜底
        return {"name": Path(path).parent.name, "description": ""}, text.strip()

    # 找结束的 ---
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        raise ValueError(f"{path}: frontmatter 缺少结束的 ---")

    meta = {}
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"').strip("'")

    body = "\n".join(lines[end + 1:]).strip()
    return meta, body


# ============================================================
# 第三部分：三层渐进式披露加载器
# ============================================================

class SkillRegistry:
    """
    模拟客户端的 Skill 发现机制：
      第一层 catalog()      —— 只解析 frontmatter，元数据常驻上下文
      第二层 load_body()    —— 模型选中后，才加载 SKILL.md 正文
      第三层 load_resource()—— 正文引用 references/ 时，按需加载
    """

    def __init__(self, root):
        self.root = Path(root)
        self._index = {}       # name -> {"dir", "meta", "body"}
        self._scan()

    def _scan(self):
        """扫描目录，只建索引——注意这里不读正文，这就是第一层的关键"""
        if not self.root.exists():
            raise FileNotFoundError(f"技能目录不存在：{self.root}")
        for skill_md in sorted(self.root.glob("*/SKILL.md")):
            meta, _ = parse_skill_md(skill_md)
            name = meta.get("name", skill_md.parent.name)
            self._index[name] = {
                "dir": skill_md.parent,
                "meta": meta,
                "body": None,   # 懒加载：用到才读
            }

    def catalog(self):
        """第一层：返回所有技能的元数据（给模型看「有什么」）"""
        return [
            {"name": v["meta"].get("name", k),
             "description": v["meta"].get("description", "")}
            for k, v in self._index.items()
        ]

    def catalog_text(self):
        """把目录格式化成给模型的文本"""
        lines = ["可用技能清单："]
        for item in self.catalog():
            lines.append(f"- {item['name']}: {item['description']}")
        return "\n".join(lines)

    def load_body(self, name):
        """第二层：加载完整正文"""
        if name not in self._index:
            raise KeyError(f"未知技能：{name}")
        entry = self._index[name]
        if entry["body"] is None:
            _, body = parse_skill_md(entry["dir"] / "SKILL.md")
            entry["body"] = body
        return entry["body"]

    def load_resource(self, name, relpath):
        """第三层：按需加载技能包里的资源文件（带路径校验防越界）"""
        if name not in self._index:
            raise KeyError(f"未知技能：{name}")
        target = (self._index[name]["dir"] / relpath).resolve()
        base = self._index[name]["dir"].resolve()
        if base not in target.parents:
            raise ValueError(f"资源路径越界：{relpath}")
        return target.read_text(encoding="utf-8-sig")


# ============================================================
# 第四部分：四个递进练习
# ============================================================

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def pick_skill(catalog_text, question):
    """让模型只看目录（元数据），判断该用哪个技能"""
    system = (
        "你是一个技能路由器。下面列出可用技能。\n"
        "根据用户问题，选出最该使用的一个技能。\n"
        "只输出技能名称，不要解释、不要标点。\n"
        "如果没有合适的技能，输出 NONE。\n\n" + catalog_text
    )
    answer = chat(question, system=system).strip()
    m = re.search(r"[a-z][a-z0-9-]*", answer)
    return m.group(0) if m else answer


def main():
    registry = SkillRegistry(SKILLS_DIR)

    # ---------- 练习 1：第一层 —— 只看元数据 ----------
    section("练习 1：第一层 · 元数据目录（常驻上下文）")
    cat = registry.catalog_text()
    print(cat)
    cat_tokens = count_tokens(cat)
    print(f"\n目录 token 数（Ollama 精确统计）：{cat_tokens}")
    print("→ 这就是常驻上下文的成本：几十到一百 token，换来选择能力。")

    # ---------- 练习 2：模型用目录做路由 ----------
    section("练习 2：路由 · 模型只看目录，判断调用哪个技能")
    questions = [
        "帮我把今天的会议记录整理成纪要",
        "E001 今天加班 3 小时，项目是 CRM 重构，帮我录入",
        "今天天气怎么样",
    ]
    for q in questions:
        choice = pick_skill(cat, q)
        print(f"  问：{q}\n  → 选中：{choice}")

    # ---------- 练习 3：第二层 —— 加载正文后行为变化 ----------
    section("练习 3：第二层 · 加载 SKILL.md 正文后，模型按技能规则输出")
    notes = "今天讨论了新官网。张三说设计稿周五给，李四担心工期。最后决定先上线简版，下月再加登录。"
    q3 = f"把这段会议记录整理一下：\n{notes}"

    print("\n【不加载技能】")
    print(chat(q3))

    print("\n【加载 meeting-notes 技能正文】")
    body = registry.load_body("meeting-notes")
    body_tokens = count_tokens(body)
    print(f"（正文 token 数：{body_tokens}，仅选中后才进上下文）")
    print(chat(q3, system=body))

    # ---------- 练习 4：第三层 —— 按需加载资源 ----------
    section("练习 4：第三层 · 按需加载 references/ 资源")
    q4 = "12/03/2026 给 E001 录 13 小时工时，项目叫「随便写写」，直接提交"
    hr_body = registry.load_body("hr-data-entry")

    print("\n【只看正文：知道要去查规则，但不知道具体规则】")
    print(chat(q4, system=hr_body))

    rules = registry.load_resource("hr-data-entry", "references/work-hours-rules.md")
    rules_tokens = count_tokens(rules)
    print(f"\n【加载细则后（{rules_tokens} token，只在处理工时时才加载）】")
    print(chat(q4, system=hr_body + "\n\n--- 补充规则 ---\n" + rules))

    # ---------- 成本对比 ----------
    section("成本对比：全量塞入 vs 渐进式披露")
    all_body = sum(count_tokens(registry.load_body(n)) for n in registry._index)
    all_rules = rules_tokens
    full = cat_tokens + all_body + all_rules
    progressive = cat_tokens + body_tokens   # 本次任务加载 meeting-notes 正文
    print(f"  全量加载（元数据 + 所有正文 + 所有资源）：约 {full} token")
    print(f"  渐进式（元数据 + 本次所需正文）：        约 {progressive} token")
    print(f"  节省：约 {full - progressive} token（{(full - progressive) * 100 // full}%）")

    section("完成")
    print("三层回顾：")
    print("  ① catalog()       —— 元数据常驻，负责「选哪个」")
    print("  ② load_body()     —— 选中后加载正文，负责「怎么做」")
    print("  ③ load_resource() —— 遇到细节再加载，负责「做到位」")
    print("关键：Skill 不是 MCP 方法，是客户端按 SKILL.md 标准自己发现、自己加载的知识包。")


if __name__ == "__main__":
    main()
