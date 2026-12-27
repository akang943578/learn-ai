# 对应文章:第三节「长度(范数)和距离」。
# 来源:文章第三节的代码块,只补了 import。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec3_norm.py
# 输入:无。
import torch

v = torch.tensor([3.,4.])
print("L2", v.norm().item(), "L1", v.norm(1).item(), "Linf", v.abs().max().item())
u = v / v.norm(); print("单位向量", u.tolist(), "长度", u.norm().item())
p = torch.tensor([1.,1.]); q = torch.tensor([4.,5.]); print("距离", (p-q).norm().item())
