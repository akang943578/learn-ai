# 对应文章:第八节「先搞懂一个词:one-hot(独热)」里的 F.one_hot 示例。
# 来源:文章第八节的代码块,原样,只补了 import。
# 运行:在 0.5-probability 目录下 python demos/sec8_one_hot.py
# 输入:无。
import torch
import torch.nn.functional as F

idx = torch.tensor([0, 2, 1])            # 蓝、绿、红 的编号
print(F.one_hot(idx, num_classes=4))
