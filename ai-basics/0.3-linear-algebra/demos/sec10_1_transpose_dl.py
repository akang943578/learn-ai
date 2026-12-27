# 对应文章:第十节「高维张量:只交换最后两维」「它在深度学习里用在哪」「一个陷阱:转置不复制数据」。
# 来源:文章这几小节的四个代码块,按顺序合并,只补了 import。
#       lin、Q、K 是随机初始化的,文章只打印形状和 True,不受随机数影响。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec10_1_transpose_dl.py
# 输入:无。
import torch

B = torch.zeros(2,5,3)
print(B.transpose(-2,-1).shape, B.mT.shape, B.permute(0,2,1).shape)

lin = torch.nn.Linear(3, 2); x = torch.randn(5, 3)
print(tuple(lin.weight.shape), tuple((x @ lin.weight.T).shape))

Q = torch.randn(4,8); K = torch.randn(4,8)
scores = Q @ K.T
print(tuple(Q.shape), tuple(K.T.shape), tuple(scores.shape), torch.allclose(scores[1,2], Q[1] @ K[2]))

A = torch.tensor([[1,2,3],[4,5,6]])
T = A.T; T[0,0] = 100
print(A.tolist(), A.T.is_contiguous())
print(A.T.contiguous().view(6).tolist())
