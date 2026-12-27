# 对应文章:5.1 小节「softmax:把分数变成概率」,包括 softmax 的两个性质、对矩阵每一行做 softmax、先减最大值。
# 来源:文章 5.1 小节的五个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec5_1_softmax.py
# 输入:无。
import torch

z = torch.tensor([2.0, 1.0, 0.1])
e = torch.exp(z)
print(e, e.sum())
print(torch.softmax(z, 0))

print(torch.allclose(torch.softmax(z+10, 0), torch.softmax(z, 0)))
print(torch.softmax(z*10, 0))

print(torch.softmax(torch.tensor([[2.,1.,0.1],[0.,0.,0.]]), 1))

z = torch.tensor([[1.,2.,3.],[1000.,1000.,1000.]])
naive = torch.exp(z)/torch.exp(z).sum(1,keepdim=True)
print(naive)

zs = z - z.max(1,keepdim=True).values
st = torch.exp(zs)/torch.exp(zs).sum(1,keepdim=True)
print(st, st.sum(1))
print(torch.allclose(st, torch.softmax(z,1)))
