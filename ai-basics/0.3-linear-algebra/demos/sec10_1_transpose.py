# 对应文章:第十节「转置」开头到「向量的转置:列向量和行向量」。
# 来源:文章这几小节的五个代码块,按顺序合并,只补了 import。
#       最后一段对一维张量用 .T,会在标准错误里打印 UserWarning,这是文章要演示的。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec10_1_transpose.py
# 输入:无。
import torch

A = torch.tensor([[1,2,3],[4,5,6]])
print(A.shape, A.T.shape)
print(A.T.tolist())
print(A[0,2].item(), A.T[2,0].item(), A[1,0].item(), A.T[0,1].item())
print(torch.equal(A.T.T, A))

S = torch.arange(1,10).reshape(3,3)
print(S.tolist()); print(S.T.tolist())

X = torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
G = X.T @ X
print(G.tolist(), torch.equal(G, G.T))

a = torch.tensor([[1.],[2.],[3.]]); b = torch.tensor([[4.],[5.],[6.]])
print((a.T @ b).tolist(), (a.T @ b).shape, (a @ b.T).shape)

v = torch.tensor([1.,2.,3.])
print(v.T.shape)
