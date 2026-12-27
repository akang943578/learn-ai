# 对应文章:第十一节第 1 条「反向传播两次」。
# 来源:文章第十一节第 1 条的代码块,原样,只补了 import torch。
# 运行:在 0.6-backprop 目录下 python demos/sec11_1_backward_twice.py。
#   这个文件故意触发报错:第二次 backward() 抛出 RuntimeError,退出码是 1。
import torch

x = torch.tensor(2., requires_grad=True)
L = x*x*x
L.backward()
L.backward()
