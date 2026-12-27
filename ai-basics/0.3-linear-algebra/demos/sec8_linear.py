# 对应文章:第八节「"线性"到底是什么意思」。
# 来源:文章第八节的两个代码块,按顺序合并。补了 import,补了第六节定义的 A = [[2, 1], [0, 1]]。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec8_linear.py
# 输入:无。
import torch

A = torch.tensor([[2.,1.],[0.,1.]])  # 补:第六节的 A

f = lambda z: A @ z
a1 = torch.tensor([1.,2.]); b1 = torch.tensor([3.,-1.]); c = 5.
print(torch.allclose(f(a1+b1), f(a1)+f(b1)), torch.allclose(f(c*a1), c*f(a1)), f(torch.zeros(2)).tolist())

g = lambda z: A @ z + torch.tensor([1.,1.])
print(torch.allclose(g(a1+b1), g(a1)+g(b1)), g(torch.zeros(2)).tolist())
