# 对应文章:第五节「层层叠加会爆炸」。
# 来源:文章第五节的代码块,原样,只补了 import。
# 文章输出里的「十层的方差」两行不是这段代码打印的,文章没有给那部分代码,这里没有。
# 文章没有给随机种子,所以数字每次略有不同。
# 运行:在 0.5-probability 目录下 python demos/sec5_scale_by_sqrt_n.py
# 输入:无。
import math
import torch

h = torch.randn(512, 1000)
W = torch.randn(1000, 1000)
print((h @ W).var())                              # 不缩放
print((h @ (W / math.sqrt(1000))).var())          # 除以 √n
