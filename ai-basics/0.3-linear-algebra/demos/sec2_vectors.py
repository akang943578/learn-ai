# 对应文章:第二节「向量:箭头,也是一串数」。
# 来源:文章第二节的代码块,只补了 import。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec2_vectors.py
# 输入:无。
import torch

a = torch.tensor([3.,1.]); b = torch.tensor([1.,2.])
print("a+b", (a+b).tolist(), "2a", (2*a).tolist(), "a-b", (a-b).tolist())
