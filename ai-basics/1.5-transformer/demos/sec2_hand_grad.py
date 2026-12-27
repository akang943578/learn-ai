# 对应文章:第二节「为什么加法能让梯度"直通"」:10 层 f(x)=0.05x 有无残差的导数(9.77e-14 和 1.629),x + tanh(x) 在 0.5 处的导数 1.7864。
# 来源:原始脚本 hand_grad.py,原样。
# 运行:在 1.5-transformer 目录下 python demos/sec2_hand_grad.py
# 输入:无。几秒。
import torch
# 每层 f(x)=0.05x(手工设的斜率),叠 10 层,比较有无残差时输出对输入的导数
for resid in [False, True]:
    x = torch.tensor(2.0, requires_grad=True); h = x
    for _ in range(10): h = h + 0.05 * h if resid else 0.05 * h
    h.backward(); print("resid" if resid else "plain", "out=%.6g" % h.item(), "dout/dx=%.6g" % x.grad.item())
# 一层 x + tanh(x) 在 x=0.5 的导数
x = torch.tensor(0.5, requires_grad=True); y = x + torch.tanh(x); y.backward()
print("d(x+tanh x)/dx at 0.5 =", round(x.grad.item(), 4), "tanh'(0.5)=", round(1 - torch.tanh(torch.tensor(0.5)).item() ** 2, 4))
