# 对应文章:2.4 第一节 1.2(全连接层是什么)、1.3(投影层手算)。
# 来源:改稿时补的脚本,玩具尺寸,权重手设,验证正文表格里的数。
# 运行:python fc_toy.py(CPU,1 秒)
# 输入:无。
import torch
import torch.nn.functional as F

# 1) 一个全连接层:2 个输入 -> 3 个输出,每个输出都用到全部输入
x = torch.tensor([1.0, 2.0])
W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
fc = torch.nn.Linear(2, 3, bias=False)
with torch.no_grad():
    fc.weight.copy_(W1)
h = fc(x)
print("输入 x", x.tolist())
for i in range(3):
    a, b = W1[i].tolist()
    print(f"输出{i} = {a:g}*1 + {b:g}*2 = {h[i].item():g}")
print("nn.Linear 结果", h.tolist())
print("连线数 2x3 =", fc.weight.numel())

# 2) 接上 GELU 和第二个全连接层:2 -> 3 -> 4
g = F.gelu(h)
W2 = torch.tensor([[1.0, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]])
y = W2 @ g
print("GELU", [round(v, 3) for v in g.tolist()])
print("输出 4 维", [round(v, 3) for v in y.tolist()])

# 3) 真实投影层的权重个数(LLaVA-1.5:1024 -> 4096 -> 4096)
n = 1024 * 4096 + 4096 + 4096 * 4096 + 4096
print("LLaVA-1.5 投影层参数", f"{n:,}")
