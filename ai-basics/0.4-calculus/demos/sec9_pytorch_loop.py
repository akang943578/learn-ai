# 对应文章:第九节「PyTorch 里的标准写法」,SGD 训练循环和 backward() 的梯度累加。
# 来源:文章第九节的两个代码块,按顺序合并。补了 import、数据 X、Y(和 sec7_fit_line.py 相同,种子 0),
#   以及训练后打印 w、b 的一行(文章正文写的结果是 w=2.0304,b=0.9181)。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec9_pytorch_loop.py
# 输入:无。
import torch

torch.manual_seed(0)
X = torch.rand(30) * 4
Y = 2 * X + 1 + 0.5 * torch.randn(30)

w = torch.tensor(0., requires_grad=True)
b = torch.tensor(0., requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.1)
for i in range(100):
    opt.zero_grad()                       # 1. 清空上一步的梯度
    loss = ((w*X + b - Y)**2).mean()      # 2. 前向计算损失
    loss.backward()                       # 3. 反向传播,算梯度
    opt.step()                            # 4. 按梯度更新参数
print(f"w={w.item():.4f} b={b.item():.4f}")

x = torch.tensor(3., requires_grad=True)
(x**2).backward();  print(x.grad.item())   # 6.0
(x**2).backward();  print(x.grad.item())   # 12.0  累加了
x.grad.zero_();  (x**2).backward();  print(x.grad.item())   # 6.0
