# 对应文章:2.2 第一节 1.1(小图按像素和按块的 token 数)、1.3(2×2 块拉平乘矩阵、步长 2 的卷积等价)、1.5(位置向量相加)、第三节 3.3(3 个 token 的 rollout 手算)。
# 来源:改稿时补的小例子脚本,所有数字都是手设的。
# 运行:python toy.py > toy.out(CPU,几秒)
# 输入:无。
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

# 1.1 一张 4×4 的小图:按像素切 / 按 2×2 块切
for p in (1, 2):
    T = (4 // p) ** 2
    print(f'1.1 块边长 {p}: token {T}  分数表 {T}x{T}={T*T}')

# 1.3 一块 2×2、1 个颜色,变成 2 维向量
blk = torch.tensor([0.8, 0.6, 0.2, 0.0])
# 下面按 PyTorch 的存储顺序写每个输出一行,是正文行向量写法中 W 的转置。
W = torch.tensor([[1., 1, 0, 0],      # 输出第 1 维的 4 个权重
                  [1., 0, -1, 0]])    # 输出第 2 维的 4 个权重
lin = nn.Linear(4, 2)
with torch.no_grad():
    lin.weight.copy_(W); lin.bias.zero_()
    print('1.3 拉平乘矩阵', [round(v, 3) for v in lin(blk).tolist()])

# 1.3 4×4 的图切成 4 块 2×2;拉平乘矩阵 vs 步长 2 的卷积
img = torch.tensor([[0.8, 0.6, 0.1, 0.3],
                    [0.2, 0.0, 0.5, 0.9],
                    [0.4, 0.4, 0.7, 0.1],
                    [0.6, 0.2, 0.0, 1.0]])
x = img[None, None]                              # (1, 1, 4, 4)
p = x.unfold(2, 2, 2).unfold(3, 2, 2)            # (1, 1, 2, 2, 2, 2)
p = p.reshape(1, 4, 4)                           # 4 块,每块 4 个数
conv = nn.Conv2d(1, 2, kernel_size=2, stride=2)
with torch.no_grad():
    conv.weight.copy_(W.view(2, 1, 2, 2)); conv.bias.zero_()
    a = lin(p)[0]
    b = conv(x).flatten(2).transpose(1, 2)[0]
for i in range(4):
    print(f'1.3 块{i} {[round(v, 2) for v in p[0, i].tolist()]}')
    print(f'    拉平 {[round(v, 2) for v in a[i].tolist()]}'
          f' 卷积 {[round(v, 2) for v in b[i].tolist()]}')
print('1.3 两种做法最大差', float((a - b).abs().max()))

# 1.5 3 个 token(2 维)加上各自位置的位置向量
tok = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
pos = torch.tensor([[0.1, 0.2], [0.3, -0.1], [-0.2, 0.0]])
print('1.5 token+位置', [[round(v, 2) for v in r] for r in (tok + pos).tolist()])
print('1.5 token 0 和 1 相加前相同:', torch.equal(tok[0], tok[1]),
      ' 相加后相同:', torch.equal((tok + pos)[0], (tok + pos)[1]))

# 3.3 rollout:3 个 token,token 0 当 [CLS]
A1 = np.array([[1., 0, 0], [0, 0, 1], [0, 0, 1]])   # 第 1 层
A2 = np.array([[0., 1, 0], [0, 1, 0], [0, 0, 1]])   # 第 2 层
f = lambda A: (A + np.eye(3)) / 2                   # 加残差,每行和仍为 1
R = f(A2) @ f(A1)
print('3.3 第2层 CLS 行', A2[0].tolist(), ' 加残差', f(A2)[0].tolist())
print('3.3 第1层 加残差后', f(A1)[0].tolist(), f(A1)[1].tolist())
print('3.3 rollout CLS 行', R[0].round(3).tolist())
