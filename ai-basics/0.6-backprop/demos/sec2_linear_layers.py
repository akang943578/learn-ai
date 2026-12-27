# 对应文章:第二节「为什么必须有这一步」,两层线性等于一层、中间加 ReLU 就不同。
# 来源:文章第二节的代码块,原样,只补了 import torch。
# 运行:在 0.6-backprop 目录下 python demos/sec2_linear_layers.py。不需要输入文件。
# 注意:文章代码没有设随机种子,每次运行的三个数都不同;要看的是前两个数相等、第三个数不同。
import torch

W1 = torch.randn(3, 2);  W2 = torch.randn(1, 3);  x = torch.randn(2)
print((W2 @ (W1 @ x)).item())          # 先过第一层,再过第二层
print(((W2 @ W1) @ x).item())          # 把两层合成一层
print((W2 @ torch.relu(W1 @ x)).item())  # 两层之间加一个 ReLU
