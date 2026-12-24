"""loss 直觉实验：纯标准库，不装 PyTorch 也能看懂「训练在优化什么」

用法：python code/loss_lab.py
实验 1：交叉熵 loss = -ln(p_正确答案)，手算不同置信度下的扣分
实验 2：一个只有一个参数的玩具模型，梯度下降 30 步，看 loss 如何下降
"""

import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def cross_entropy(probs, correct_idx):
    """多分类交叉熵：-ln(p_正确答案)"""
    return -math.log(max(probs[correct_idx], 1e-12))


def main():
    print("=" * 70)
    print("loss 直觉实验")
    print("=" * 70)

    print("\n实验 1 · 交叉熵 loss = -ln(p_正确答案)")
    print("（假设 3 个候选词，正确答案是第 0 个；只看模型给正确答案多大概率）\n")
    print(f"{'正确答案概率 p':>15} | {'loss = -ln(p)':>14} | 直觉")
    print("-" * 70)
    for p, note in [
        (0.99, "几乎确定答对，几乎不扣分"),
        (0.90, "很稳"),
        (0.50, "抛硬币"),
        (0.10, "答错倾向明显，重罚"),
        (0.01, "非常自信地答错，罚到肉疼"),
    ]:
        print(f"{p:>15.2f} | {-math.log(p):>14.3f} | {note}")
    print("\n关键：-ln(p) 越接近 0 越好；p → 0 时 loss → +∞。")
    print("所以模型「自信地答错」比「含糊地答错」罚得狠得多。")

    print("\n" + "=" * 70)
    print("实验 2 · 训练 = 调参数让 loss 变小（单参数玩具模型）")
    print("=" * 70)
    print("设 3 个候选：正确答案 logit = w，另两个固定为 0。")
    print("初始 w = -2.0（模型很不喜欢正确答案），用梯度下降更新 w：\n")

    w = -2.0
    lr = 0.3
    print(f"{'步数':>5} | {'w':>8} | {'p(正确)':>9} | {'loss':>8}")
    print("-" * 42)
    for step in range(31):
        probs = softmax([w, 0.0, 0.0])
        loss = cross_entropy(probs, 0)
        if step % 5 == 0:
            print(f"{step:>5} | {w:>8.4f} | {probs[0]:>9.4f} | {loss:>8.4f}")
        # d(loss)/dw = p(正确) - 1
        grad = probs[0] - 1.0
        w -= lr * grad

    print("\n读表：模型并没有「学到新知识」，只是把 w 往让 loss 更小的方向挪了 30 步。")
    print("真实微调一模一样，只是要调的是上亿个权重，且 loss 由整句每个 token 平均而来。")


if __name__ == "__main__":
    main()
