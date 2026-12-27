# 对应文章:第一节「张量是什么」,包括创建、数据类型、索引与切片。
# 来源:文章第一节的四个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec1_tensor_basics.py
# 输入:无。
import torch

x = torch.tensor([[1,2,3],[4,5,6]])
print(x, x.shape, x.dtype, x.ndim, x.numel())

print(torch.zeros(2,3), torch.arange(6), torch.ones(2,2)*3)
torch.manual_seed(0); r = torch.randn(2,3); print(r)

print(torch.tensor([1.5,2]).dtype, torch.tensor([1,2]).dtype)
print(torch.arange(4.).dtype, (torch.arange(4)/2).dtype, torch.tensor([1,2],dtype=torch.float16).dtype)

print(x[0], x[:,1], x[1,2], x[:,1:], x[x>3])
