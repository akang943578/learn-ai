# 对应文章:第二节「形状变换」,包括 reshape、转置与 permute、沿某一维求和。
# 来源:文章第二节的四个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec2_shapes.py
# 输入:无。
import torch

a = torch.arange(12)
print(a.reshape(3,4))
print(a.reshape(2,-1).shape)

b = a.reshape(3,4)
print(b.T.shape, b.permute(1,0).shape)
img = torch.zeros(2,3,4); print(img.permute(1,2,0).shape)

x = torch.zeros(8,3,32,32)
print(x.permute(0,2,3,1).shape, x.reshape(8,-1).shape, x.mean((2,3)).shape)

print(b.sum(), b.sum(0), b.sum(1), b.sum(1,keepdim=True).shape, b.float().mean(0))
