# 对应文章:第八节「完整流程:从打分到损失」和「真实分布不是 one-hot 的情况」。
# 来源:文章第八节这两小节的代码块,按顺序合并,只补了 import。
#       第二段用到的 logits、q 就是第一段定义的。
# 运行:在 0.5-probability 目录下 python demos/sec8_cross_entropy.py
# 输入:无。
import math
import torch
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.0, 0.1])
q = F.softmax(logits, 0)
print(q.tolist())
print(-math.log(q[0].item()))
print(F.cross_entropy(logits[None], torch.tensor([0])).item())

p = torch.tensor([0.6, 0.3, 0.1])
print(-(p * q.log()).sum())
print(F.cross_entropy(logits[None], p[None]))
