# 对应文章:第九节「矩阵乘法 = 把变换一个接一个做」的「手算」。
# 来源:文章第九节的两个代码块,按顺序合并。补了 import,补了第七节定义的 w = (3, 2)。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec9_matmul.py
# 输入:无。
import torch

w = torch.tensor([3.,2.])  # 补:第七节的 w

M = torch.tensor([[1.,2.],[3.,4.]]); N = torch.tensor([[5.,6.],[7.,8.]])
print("M@N", (M@N).tolist(), "N@M", (N@M).tolist(), "MN==NM", torch.allclose(M@N,N@M))
print("M*N 逐元素", (M*N).tolist())

print(torch.allclose((M@N)@w, M@(N@w)))
