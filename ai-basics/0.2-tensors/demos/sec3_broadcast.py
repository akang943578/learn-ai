# 对应文章:第三节「广播:形状对不上时发生什么」。
# 来源:文章第三节的两个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec3_broadcast.py
# 输入:无。
# 注意:最后一行 (2,3) + (2,) 是文章故意演示的报错,脚本会在这里抛出 RuntimeError 并以退出码 1 结束。
import torch

m = torch.arange(6).reshape(2,3); v = torch.tensor([10,20,30])
print(m+v)
col = torch.tensor([[100],[200]]); print(m+col)

print((torch.arange(3).reshape(3,1)+torch.arange(4)).shape)
print((torch.zeros(2,3)+torch.zeros(2,1)).shape)
torch.zeros(2,3)+torch.zeros(2)
