"""Python 作用域补强实验：global 与默认参数绑定时机

用法：python code/python_scope_lab.py
说明：四个对照实验，全部用输出证明，不靠背规则。
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODEL = "qwen2.5:7b"


def demo_read():
    """实验 1：只读取全局变量，不赋值 → 正常。"""
    print("  [读全局] MODEL =", MODEL)


def demo_shadow():
    """实验 2：函数内赋值但没写 global → 新建局部变量，遮蔽全局。"""
    MODEL = "deepseek-r1:7b"
    print("  [局部遮蔽] 函数内 MODEL =", MODEL)


def demo_unbound():
    """实验 3：先读后写，又没写 global → UnboundLocalError。"""
    print("  [先读] 全局 MODEL =", MODEL)
    MODEL = "deepseek-r1:7b"


def demo_global():
    """实验 4：声明 global → 真正修改模块级变量。"""
    global MODEL
    MODEL = "deepseek-r1:7b"
    print("  [global 修改] 函数内 MODEL =", MODEL)


def demo_default_arg(model=MODEL):
    """默认参数在【函数定义时】求值并绑定，之后改全局 MODEL 不影响它。"""
    return model


def main():
    print("=" * 66)
    print("Python 作用域对照实验")
    print("=" * 66)

    print(f"\n初始全局 MODEL = {MODEL}")

    print("\n实验 1 · 只读全局")
    demo_read()

    print("\n实验 2 · 函数内赋值但没写 global")
    demo_shadow()
    print(f"  回到函数外，全局 MODEL = {MODEL}   ← 没被改动")

    print("\n实验 3 · 先读后写，没写 global")
    try:
        demo_unbound()
    except UnboundLocalError as e:
        print(f"  触发异常：{type(e).__name__}: {e}")

    print("\n实验 4 · 加 global 声明")
    demo_global()
    print(f"  回到函数外，全局 MODEL = {MODEL}   ← 这次真的改了")

    print("\n实验 5 · 默认参数绑定时机")
    print(f"  demo_default_arg() 返回 = {demo_default_arg()}")
    print("  尽管全局 MODEL 已变成 deepseek-r1:7b，默认值仍是定义时的 qwen2.5:7b")

    print("\n" + "=" * 66)
    print("结论：读全局不用 global；在函数里给全局名字赋值，必须 global；")
    print("      更推荐用参数传入 / return 返回，少用 global。")
    print("=" * 66)


if __name__ == "__main__":
    main()
