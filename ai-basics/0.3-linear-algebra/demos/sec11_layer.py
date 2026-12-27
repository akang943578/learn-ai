# 对应文章:第十一节「神经网络的一层」。
# 来源:文章第十一节的两个代码块,按顺序合并,只补了 import。
#       X、W、b 和 nn.Linear 都是随机的,文章只打印形状和 True,不受随机数影响。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec11_layer.py
# 输入:无。
import torch

X = torch.randn(4,3); W = torch.randn(3,2); bvec = torch.randn(2)
Y = X@W + bvec
print("X", tuple(X.shape), "W", tuple(W.shape), "b", tuple(bvec.shape), "Y", tuple(Y.shape))

lin = torch.nn.Linear(3, 2)
print(tuple(lin.weight.shape), tuple(lin.bias.shape))
print(torch.allclose(lin(X), X @ lin.weight.T + lin.bias, atol=1e-6))
