# 对应文章:第十节「行列式」的「先用一个例子看懂」和「三维:面积变成体积」。
# 来源:文章这两小节的代码块,按顺序合并,只补了 import。
#       行列式部分的几张表(八种变换、圆的面积、ε、性质、200 维 slogdet)文章里没有给代码块,这里没有补写。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec10_2_det.py
# 输入:无。
import torch

M = torch.tensor([[3., 1.], [1., 2.]])
print(3*2 - 1*1, torch.det(M).item())

print(torch.det(torch.diag(torch.tensor([2., 3., 4.]))).item())
E = torch.tensor([[1.,2.,3.],[0.,1.,4.],[5.,6.,0.]]); print(torch.det(E).item())
F = torch.tensor([[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]])
print(torch.det(F).item(), torch.linalg.matrix_rank(F).item())
