# 对应文章:第十一节第 2 条「原地修改」。
# 来源:文章第十一节第 2 条的代码块,原样,只补了 import torch。
# 运行:在 0.6-backprop 目录下 python demos/sec11_2_inplace.py。
#   这个文件故意触发报错:backward() 抛出 RuntimeError(Exp 的输出被原地改了),退出码是 1。
import torch

x = torch.tensor([1., 2.], requires_grad=True)
t = torch.exp(x)
t += 1                 # 原地修改
t.sum().backward()
