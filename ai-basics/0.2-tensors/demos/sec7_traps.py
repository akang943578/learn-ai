# 对应文章:第七节「几个悄悄出错的陷阱」的 1~3:切片是视图、NumPy 和 PyTorch 共享内存、view 和 reshape 的区别。
# 来源:文章第七节的三个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec7_traps.py
# 输入:无。
# 注意:最后一行对转置后的张量调用 view 是文章故意演示的报错,脚本会在这里抛出 RuntimeError 并以退出码 1 结束。
import numpy as np
import torch

a1 = torch.arange(4); v1 = a1[1:3]; v1[0] = -1; print(a1)
c1 = a1.clone(); c1[0] = 7; print(a1, c1)

n = np.arange(3); t = torch.from_numpy(n); t[0] = 99; print(n, t)

print(a1.reshape(2,2).is_contiguous(), a1.reshape(2,2).T.is_contiguous())
a1.reshape(2,2).T.view(4)
