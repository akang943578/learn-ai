# 对应文章:第三节「偏导数」,x²y 在 (3, 2) 处的两个偏导数。
# 来源:文章第三节的代码块,只补了 import。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec3_partial.py
# 输入:无。
import torch

x = torch.tensor(3., requires_grad=True)
y = torch.tensor(2., requires_grad=True)
z = x**2 * y
z.backward()
print(z.item(), x.grad.item(), y.grad.item())
