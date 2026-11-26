# -*- coding: utf-8 -*-
"""环境自检脚本：跑通它，说明 Python + PyTorch 装对了。

用法（在项目根目录、已激活虚拟环境的终端里）：
    python src/check_env.py

全部输出 PASS 才算通过。任何一项 FAIL，把整段输出发给我。
"""

import sys


def line(title):
    print("\n" + "=" * 46)
    print(title)
    print("=" * 46)


def main():
    ok = True

    line("1. Python")
    print("版本 :", sys.version.split()[0])
    print("路径 :", sys.executable)
    print("PASS" if sys.version_info >= (3, 10) else "FAIL: 需要 Python 3.10 以上")

    line("2. PyTorch")
    try:
        import torch
    except ImportError:
        print("FAIL: 没装 torch。回到步骤 2 装包，或检查虚拟环境有没有激活。")
        return 1
    print("版本 :", torch.__version__)
    print("设备 :", "cuda" if torch.cuda.is_available() else "cpu")
    print("PASS")

    line("3. 张量运算")
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    c = a @ b
    expect = torch.tensor([[19.0, 22.0], [43.0, 50.0]])
    if torch.allclose(c, expect):
        print("矩阵乘法结果正确:", c.tolist())
        print("PASS")
    else:
        print("FAIL:", c.tolist())
        ok = False

    line("4. 自动求导")
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    y = (x ** 2).sum()
    y.backward()
    if torch.allclose(x.grad, torch.tensor([4.0, 6.0])):
        print("梯度正确:", x.grad.tolist())
        print("PASS")
    else:
        print("FAIL: 梯度是", x.grad)
        ok = False

    line("5. 最小训练闭环")
    torch.manual_seed(0)
    xs = torch.rand(256, 1) * 10
    ys = 3.0 * xs + 2.0 + torch.randn(256, 1) * 0.5

    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()

    first_loss = last_loss = None
    for step in range(300):
        pred = model(xs)
        loss = loss_fn(pred, ys)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 0:
            first_loss = loss.item()
        last_loss = loss.item()

    print(f"第 0 步 loss   : {first_loss:.4f}")
    print(f"第 299 步 loss : {last_loss:.4f}")
    print(f"学到的参数      : w={model.weight.item():.2f}  b={model.bias.item():.2f}  (真值 3.00 / 2.00)")
    if last_loss < first_loss / 2 and abs(model.weight.item() - 3.0) < 0.5:
        print("PASS")
    else:
        print("FAIL: 模型没收敛，环境可能有问题")
        ok = False

    line("结论")
    print("环境可用，可以开始做项目了。" if ok else "有问题，把上面的输出发给我。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())