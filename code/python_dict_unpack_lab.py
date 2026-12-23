"""Python 字典解包 ** 对照实验

用法：python code/python_dict_unpack_lab.py
重点：解包不污染原字典、同名键后者覆盖前者、与 **kwargs 的关系、浅拷贝边界。
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def fake_call(prompt, **kwargs):
    """函数定义里的 **：把多出来的关键字参数收集成一个 dict。"""
    print(f"  [fake_call] prompt={prompt!r} options={kwargs}")


def main():
    print("=" * 68)
    print("Python 字典解包 ** 对照实验")
    print("=" * 68)

    opts = {"num_predict": 90}
    t = 0.3

    print("\n实验 1 · 摊平合并")
    o = {**opts, "temperature": t}
    print(f"  opts = {opts}")
    print(f"  {{**opts, 'temperature': t}} = {o}")
    print("  等价于手写：{'num_predict': 90, 'temperature': 0.3}")

    print("\n实验 2 · 为什么不直接 opts['temperature'] = t")
    a = {**opts, "temperature": 0.3}
    b = {**opts, "temperature": 1.5}
    print(f"  a = {a}")
    print(f"  b = {b}")
    print(f"  opts 仍是 {opts}   ← 原配置没被污染")

    dirty = dict(opts)
    for temp in [0.3, 1.5]:
        dirty["temperature"] = temp
        print(f"  若复用同一个字典，第 {temp} 轮：{dirty}")
    print("  共享字典时，上一轮残留的键会带给下一轮；解包每轮都生成独立新字典")

    print("\n实验 3 · 同名键：后者覆盖前者")
    base = {"temperature": 0.7, "num_predict": 90}
    left = {**base, "temperature": 0.0}
    right = {"temperature": 0.0, **base}
    print(f"  {{**base, 'temperature': 0.0}} = {left}   ← 本轮值生效")
    print(f"  {{'temperature': 0.0, **base}} = {right}  ← 被 base 里的旧值盖回去了")

    print("\n实验 4 · ** 在函数调用里是「展开成关键字参数」")
    fake_call("深夜的便利店", **o)
    print("  等价于：fake_call('深夜的便利店', num_predict=90, temperature=0.3)")
    print("  同一个 ** 符号：字典字面量里=摊平，函数调用里=按名展开，函数定义里=收集为 dict")

    print("\n实验 5 · 边界：这是浅拷贝")
    nested = {"num_predict": 90, "stop": ["。", "\n"]}
    copy = {**nested, "temperature": 0.3}
    copy["stop"].append("！")
    print(f"  原字典 stop = {nested['stop']}   ← 嵌套列表被一起改了")
    print("  顶层键值是新的，但嵌套的可变对象仍共享同一个引用；要深拷贝用 copy.deepcopy")

    print("\n" + "=" * 68)
    print("口诀：{**默认, '要改的': 新值} —— 不污染原配置，同名键后者胜。")
    print("=" * 68)


if __name__ == "__main__":
    main()
