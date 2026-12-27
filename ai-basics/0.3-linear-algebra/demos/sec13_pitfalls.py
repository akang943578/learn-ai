# 对应文章:第十三节「常见的坑」代码块的前三行。
# 来源:文章第十三节的代码块,只补了 import。
#       原代码块第 3 行故意报 RuntimeError,报错后第 4 行不会执行,
#       所以把代码块在报错那一行处拆成两个文件:本文件(退出码 1)和 sec13_mul_vs_matmul.py。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec13_pitfalls.py
# 输入:无。
import torch

v1 = torch.tensor([1.,2.,3.])
print((v1@v1).shape, v1[:,None].shape, (v1[:,None]@v1[None,:]).shape)
torch.randn(2,3) @ torch.randn(2,3)
