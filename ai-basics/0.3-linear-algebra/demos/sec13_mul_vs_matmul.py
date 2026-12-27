# 对应文章:第十三节「常见的坑」代码块的最后一行。
# 来源:文章第十三节的代码块(拆分原因见 sec13_pitfalls.py),
#       补了 import,补了第九节定义的 M = [[1, 2], [3, 4]]。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec13_mul_vs_matmul.py
# 输入:无。
import torch

M = torch.tensor([[1.,2.],[3.,4.]])  # 补:第九节的 M
print((M * torch.tensor([10.,100.])).tolist(), (M @ torch.tensor([10.,100.])).tolist())
