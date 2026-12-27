# 对应文章:第十二节「为什么必须加非线性」。
# 来源:文章第十二节的代码块,补了 import,补了 xx、W1、W2:
#       W1 形状 (3, 5)、W2 形状 (5, 2) 是正文写的;xx 的样本数(4)和随机种子文章没写,这里没设种子。
#       正文「x @ W1 @ W2 和 x @ (W1 @ W2) 一致」那句没有代码块,这里没有补写。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec12_relu.py
# 输入:无。
import torch

xx = torch.randn(4, 3); W1 = torch.randn(3, 5); W2 = torch.randn(5, 2)  # 补:正文给的形状

print(torch.allclose(torch.relu(xx@W1)@W2, xx@(W1@W2), atol=1e-5))
