# 对应文章:第四节「把整个例子手算一遍」,用 PyTorch 验证 L = (w×x + b − 10)² 的各个梯度。
# 来源:文章第四节的代码块,原样,补了 import torch。
#   文章代码块里没有打印语句,但紧跟着放了输出块。末尾两行 print 是整理时补的,
#   只为按文章输出块的格式打印出来对照,不改任何计算。
# 运行:在 0.6-backprop 目录下 python demos/sec4_torch_backward.py。不需要输入文件。
import torch

x = torch.tensor(2., requires_grad=True); w = torch.tensor(3., requires_grad=True)
b = torch.tensor(1., requires_grad=True); y = torch.tensor(10.)
z = w*x; u = z+b; e = u-y; L = e**2
for t in (z, u, e, L): t.retain_grad()      # 让中间量也保留梯度,方便查看
L.backward()                                 # 反向传播,一句话

# 以下两行是整理时补的打印
print(f"前向:  z={z.item()}  u={u.item()}  e={e.item()}  L={L.item()}")
print(f"梯度:  dL/dL={L.grad.item()}  dL/de={e.grad.item()}  dL/du={u.grad.item()}  dL/dz={z.grad.item()}  dL/dw={w.grad.item()}  dL/db={b.grad.item()}  dL/dx={x.grad.item()}")
