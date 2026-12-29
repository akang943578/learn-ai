# 对应文章:2.1 第二节 2.2(BatchNorm 的小例子:4 个数拉回均值 0、标准差 1)。
# 来源:写文章时的原始脚本。
# 运行:python bn_demo.py > bn_demo.out(几秒,CPU)。
# 输入:无。4 个数 2, 4, 6, 8 是手设的,当作一批 4 张图在同一通道上的输出。
import torch
from torch import nn
x = torch.tensor([[2.], [4.], [6.], [8.]])   # 一批 4 个数,1 个通道
bn = nn.BatchNorm1d(1)                       # 刚建好:缩放 1,偏移 0
print("均值", x.mean().item())
print("标准差", round(x.std(unbiased=False).item(), 4))
print("输出", [round(v, 4) for v in bn(x)[:, 0].tolist()])
print("可学参数", [p.tolist() for p in bn.parameters()])
