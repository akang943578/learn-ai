# 对应文章:第八节,访问中间量(非叶子张量)的 .grad 得到 None,并有一条警告。
# 来源:文章第八节的代码块,原样;补了 import torch,
#   以及片段用到但没定义的 w、x、b(取第四节的值:w = 3,x = 2,b = 1,都 requires_grad=True)。
# 运行:在 0.6-backprop 目录下 python demos/sec8_nonleaf_grad.py。不需要输入文件。警告打印在 stderr。
import torch

x = torch.tensor(2., requires_grad=True); w = torch.tensor(3., requires_grad=True)
b = torch.tensor(1., requires_grad=True)

z = w*x; L2 = (z+b-10)**2; L2.backward()
print(z.grad)
