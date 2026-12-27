# 对应文章:第二节「导数是一个"函数"」,用自动求导算 x² 在几个点的导数。
# 来源:文章第二节的代码块,只补了 import。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec2_autograd_x2.py
# 输入:无。
import torch

for v in [-2, 0, 1, 3]:
    t = torch.tensor(float(v), requires_grad=True)
    (t**2).backward()
    print(v, t.grad.item())
