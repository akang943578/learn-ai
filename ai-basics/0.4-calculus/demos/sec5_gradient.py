# 对应文章:第五节「梯度」,x²+y² 在 (3, 2) 处的梯度,以及沿负梯度、正梯度各走一步。
# 来源:文章第五节的两个代码块,按顺序合并,只补了 import。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec5_gradient.py
# 输入:无。
import numpy as np
import torch

p = torch.tensor([3., 2.], requires_grad=True)
(p**2).sum().backward()
print(p.grad.tolist())

P = np.array([3., 2.]);  G = 2 * P          # G = (6, 4)
F = lambda q: (q**2).sum()
print("f", F(P))                              # 13
print(P - 0.1*G, F(P - 0.1*G))                # 沿负梯度走
print(P - 0.25*G, F(P - 0.25*G))
print(P + 0.1*G, F(P + 0.1*G))                # 沿梯度走(反例)
