# 对应文章:第八节「它怎么让交叉熵只剩一项」。
# 来源:文章第八节的代码块,原样。补了 import,并补了片段用到的 q:
#       正文写的是 logits [2.0, 1.0, 0.1, -1.0] 经 softmax 得到 q。
# 运行:在 0.5-probability 目录下 python demos/sec8_one_hot_ce.py
# 输入:无。
import math
import torch
import torch.nn.functional as F

q = F.softmax(torch.tensor([2.0, 1.0, 0.1, -1.0]), 0)

oh = F.one_hot(torch.tensor(0), 4).float()      # [1, 0, 0, 0]
print((oh * q.log()).tolist())                    # 逐项 p × ln q
print(-(oh * q.log()).sum().item(), -math.log(q[0].item()))
