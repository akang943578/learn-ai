# 对应文章:第五节「同一个变量用了好几次:梯度要加起来」,L = x*x + x 在 x = 3 处的梯度。
# 来源:文章第五节的代码块,原样,只补了 import torch。
# 运行:在 0.6-backprop 目录下 python demos/sec5_reuse.py。不需要输入文件。
import torch

x = torch.tensor(3., requires_grad=True)
L = x*x + x
L.backward()
print(L.item(), x.grad.item())
