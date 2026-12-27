# 对应文章:第六节「为什么概率里一定要用对数」。
# 来源:文章第六节的代码块,原样,只补了 import。
# 运行:在 0.5-probability 目录下 python demos/sec6_log_sum.py
# 输入:无。
import torch

pr = torch.full((200,), 0.1)
print(pr.prod())          # 直接连乘(float32)
print(pr.log().sum())     # 每个先取 ln,再相加
