# 对应文章:2.1 第三节 3.3(两层小例子:有无近路时的梯度)。
# 来源:写文章时的原始脚本。
# 运行:python hand.py > hand.out
# 输入:无。权重 w1 = w2 = 0.1、输入 x = 2 都是手设的。
import torch
x = torch.tensor(2., requires_grad=True)
w1 = torch.tensor(.1, requires_grad=True); w2 = torch.tensor(.1, requires_grad=True)
y = w2 * (w1 * x); y.backward()
print(f'plain y {y.item():.4f} dy/dx {x.grad.item():.4f} dy/dw1 {w1.grad.item():.4f}')
x.grad = None; w1.grad = None; w2.grad = None
h = x + w1 * x; y = h + w2 * h; y.backward()
print(f'res   y {y.item():.4f} dy/dx {x.grad.item():.4f} dy/dw1 {w1.grad.item():.4f}')
