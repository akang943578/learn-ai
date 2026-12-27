# 对应文章:第七节「矩阵乘向量的两种读法」。
# 来源:文章第七节的代码块,补了 import,补了第六节定义的 A = [[2, 1], [0, 1]]。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec7_matvec.py
# 输入:无。
import torch

A = torch.tensor([[2.,1.],[0.,1.]])  # 补:第六节的 A
w = torch.tensor([3.,2.])
print("A@w", (A@w).tolist(), "列组合", (3*A[:,0]+2*A[:,1]).tolist(), "行视角", [(A[0]@w).item(),(A[1]@w).item()])
