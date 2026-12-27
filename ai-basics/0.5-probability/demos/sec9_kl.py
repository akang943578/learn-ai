# 对应文章:第九节「手算一个完整例子」末尾的 PyTorch 对照。
# 来源:文章第九节的代码块,原样,只补了 import。
# 运行:在 0.5-probability 目录下 python demos/sec9_kl.py
# 输入:无。
import torch
import torch.nn.functional as F

p = torch.tensor([0.7, 0.2, 0.1])
q = torch.tensor([0.6, 0.25, 0.15])
print((p * (p / q).log()).sum().item())                     # 手写公式
print(F.kl_div(q.log(), p, reduction='sum').item())         # PyTorch 内置
