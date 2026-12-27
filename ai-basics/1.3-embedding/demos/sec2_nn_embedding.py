# 对应文章:第二节「嵌入:给每个 token 一行可学习的数字」里的 nn.Embedding 示例。
# 来源:文章第二节的代码块,原样。
# 运行:在 1.3-embedding 目录下 python demos/sec2_nn_embedding.py(不需要数据)。
import torch, torch.nn as nn
torch.manual_seed(0)
E = nn.Embedding(5, 3)                 # 5 个 token,每个 3 维
ids = torch.tensor([2, 0, 2])          # 一句话的 3 个 token 编号
print(E(ids))
