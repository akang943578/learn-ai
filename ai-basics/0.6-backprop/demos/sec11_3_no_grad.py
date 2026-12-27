# 对应文章:第十一节第 3 条「不想记录计算图:no_grad 和 detach」。
# 来源:文章第十一节第 3 条的代码块,原样;补了 import torch,
#   以及片段用到但没定义的 x(取同一节第 2 条的 x = torch.tensor([1., 2.], requires_grad=True))。
# 运行:在 0.6-backprop 目录下 python demos/sec11_3_no_grad.py。不需要输入文件。
import torch

x = torch.tensor([1., 2.], requires_grad=True)

with torch.no_grad():
    t = x * 3
print(t.requires_grad, t.grad_fn)      # False None
t = (x * 3).detach()
print(t.requires_grad)                 # False
