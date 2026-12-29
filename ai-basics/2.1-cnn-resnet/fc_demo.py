# 对应文章:2.1 第一节 1.2(全连接层是什么:4 个输入、2 个输出的小例子)。
# 来源:写文章时的原始脚本。
# 运行:python fc_demo.py > fc_demo.out(几秒,CPU)。
# 输入:无。输入 x、权重、偏置都是手设的。
import torch
from torch import nn
layer = nn.Linear(4, 2)          # 4 个输入 → 2 个输出
with torch.no_grad():            # 换成手设的数,方便手算
    layer.weight[:] = torch.tensor([[0.5, -1., 2., 1.],
                                    [1., 0., -1., 0.5]])
    layer.bias[:] = torch.tensor([0.5, -1.])
x = torch.tensor([1., 2., 0., 3.])
print("weight 形状", tuple(layer.weight.shape))
print("bias 形状", tuple(layer.bias.shape))
n = sum(p.numel() for p in layer.parameters())
print("参数个数", n)
print("输出", layer(x).tolist())
big = nn.Linear(3072, 1000)
print("3072→1000 参数个数",
      sum(p.numel() for p in big.parameters()))
