# 对应文章:第二节 2.2、2.3 小节。
# 来源:原始脚本 flops_small.py,原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 python flops_small.py
# 输入:无。
import torch
from torch.utils.flop_counter import FlopCounterMode

# 1. 一次矩阵乘法:(2×3) @ (3×2),数字是手工设的
A = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
Bm = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
with FlopCounterMode(display=False) as c:
    C = A @ Bm
print("A @ B =", C.tolist())
print("FlopCounterMode 数出的 FLOPs:", c.get_total_flops(), " 公式 2mnk =", 2 * 2 * 2 * 3)

# 2. 一层线性层 y = x @ W(没有偏置):x 是 1×3,W 是 3×2,手工设的数
x = torch.tensor([[1., 2., 3.]], requires_grad=True)
W = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], requires_grad=True)
with FlopCounterMode(display=False) as f:
    y = x @ W
with FlopCounterMode(display=False) as b:
    y.sum().backward()
print("前向:", f.get_total_flops(), " 反向:", b.get_total_flops())
print("x.grad =", x.grad.tolist(), " W.grad =", W.grad.tolist())

# 3. 输入不需要梯度时(比如第一层直接吃原始数据),反向只算对 W 的梯度
x2 = torch.tensor([[1., 2., 3.]])
W2 = W.detach().clone().requires_grad_()
y2 = x2 @ W2
with FlopCounterMode(display=False) as b2:
    y2.sum().backward()
print("输入不要梯度时 反向:", b2.get_total_flops())
