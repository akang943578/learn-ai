# 对应文章:第六节「矩阵:一台"变换机器"」。
# 来源:文章第六节的代码块,只补了 import。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec6_matrix_columns.py
# 输入:无。
import torch

A = torch.tensor([[2.,1.],[0.,1.]])
e1 = torch.tensor([1.,0.]); e2 = torch.tensor([0.,1.])
print("A e1", (A@e1).tolist(), "A e2", (A@e2).tolist())
print("A的列", A[:,0].tolist(), A[:,1].tolist())
