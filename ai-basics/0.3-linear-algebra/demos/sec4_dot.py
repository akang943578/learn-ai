# 对应文章:第四节「点积:衡量两个向量有多"一致"」。
# 来源:文章第四节的两个代码块,按顺序合并。补了 import,
#       补了第二个代码块用到的 a = (3, 1)、b = (1, 2)(正文里写明的取值,和第二节相同)。
#       第四节「五种情形」的表没有对应代码块,没有放进来。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec4_dot.py
# 输入:无。
import math
import torch

x = torch.tensor([1.,2.,3.]); y = torch.tensor([4.,5.,6.])
print("手算", 1*4+2*5+3*6, "x@y", (x@y).item(), "(x*y).sum()", (x*y).sum().item())

a = torch.tensor([3.,1.]); b = torch.tensor([1.,2.])  # 补:正文给的 a、b
cos = (a@b)/(a.norm()*b.norm())
print("cos", cos.item(), "角度", math.degrees(math.acos(cos.item())))
