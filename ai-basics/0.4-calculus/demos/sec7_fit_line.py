# 对应文章:第七节「动手:用梯度下降拟合一条直线」第二步(手写梯度 vs 自动求导)和第三步(循环)。
# 来源:文章第七节的两个代码块,按顺序合并。补了 import 和数据 X、Y:
#   文章写的是「x 在 0 到 4 之间随机取,y = 2x + 1 再加上标准差 0.5 的噪声,30 个点」,没给代码。
#   下面这三行生成方式(种子 0)算出的起点损失 27.105228、梯度 (-22.260183, -9.407938) 和文章一致。
# 文章第二步的代码块只有一行注释「在 w=0, b=0 处,手写公式 vs PyTorch 自动求导」,
#   下面补了这两行打印,格式照文章的输出块;第三步循环后补了打印,用来对照文章第七节的表。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec7_fit_line.py
# 输入:无。
import torch

torch.manual_seed(0)
X = torch.rand(30) * 4
Y = 2 * X + 1 + 0.5 * torch.randn(30)

def manual_grad(w, b):
    e = w*X + b - Y
    return (2*e*X).mean(), (2*e).mean(), (e**2).mean()

# 在 w=0, b=0 处,手写公式 vs PyTorch 自动求导
wt = torch.tensor(0., requires_grad=True)
bt = torch.tensor(0., requires_grad=True)
lt = ((wt*X + bt - Y)**2).mean()
lt.backward()
print(f"autograd: {wt.grad.item():.6f} {bt.grad.item():.6f} {lt.item():.6f}")
gw, gb, loss = manual_grad(0., 0.)
print(f"手写公式: {gw.item():.6f} {gb.item():.6f} {loss.item():.6f}")

w, b, lr = 0., 0., 0.01
for step in range(200):
    gw, gb, loss = manual_grad(w, b)
    if step in (0, 5, 20, 60):
        print(f"步 {step:3d}  w {float(w):.3f}  b {float(b):.3f}  损失 {loss.item():.3f}")
    w -= lr * gw
    b -= lr * gb
loss = ((w*X + b - Y)**2).mean()
print(f"步 200  w {float(w):.3f}  b {float(b):.3f}  损失 {loss.item():.3f}")
