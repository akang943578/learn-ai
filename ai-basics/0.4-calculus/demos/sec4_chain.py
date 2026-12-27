# 对应文章:第四节「链式法则」,u = 3x+1,y = u²,在 x=2 处。
# 来源:文章第四节的代码块,只补了 import。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec4_chain.py
# 输入:无。
import torch

x = torch.tensor(2., requires_grad=True)
u = 3*x + 1
u.retain_grad()
y = u**2
y.backward()
print(u.item(), y.item(), u.grad.item(), x.grad.item())
