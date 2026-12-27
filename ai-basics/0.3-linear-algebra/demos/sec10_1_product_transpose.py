# 对应文章:第十节「乘积的转置:顺序要反过来」。
# 来源:文章这一小节的代码块,只补了 import。
#       最后一行 M.T @ N.T 故意报 RuntimeError(形状对不上),所以单独成一个文件,退出码是 1。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec10_1_product_transpose.py
# 输入:无。
import torch

M = torch.tensor([[1.,2.,3.],[4.,5.,6.]]); N = torch.arange(12.).reshape(3,4)
print((M@N).T.shape, (N.T@M.T).shape, torch.equal((M@N).T, N.T@M.T))
M.T @ N.T
