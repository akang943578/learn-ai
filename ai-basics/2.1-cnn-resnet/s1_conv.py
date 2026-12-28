# 对应文章:2.1 第一节(1.1 像素、1.2 平移实验、1.3 手算卷积、1.5 平移验证、1.6 形状表)。
# 来源:写文章时的原始脚本;猫图来自 Hugging Face 数据集 uoft-cs/cifar10 测试集第 0 张。
# 运行:python s1_conv.py(CPU 几秒;先用 get_cats.py 生成 cats.npy)。
# 输入:cats.npy(12 张 CIFAR-10 测试集猫图,uint8,形状 12×32×32×3)。
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
X = np.load("cats.npy")
img = X[0]                                   # 32×32×3,0~255
x = torch.tensor(img).permute(2, 0, 1).float()   # 3×32×32
print("1.1 形状", tuple(x.shape), "最小", int(x.min()), "最大", int(x.max()))
print("1.1 红通道左上 4×4:")
for r in range(4):
    print("   ", [int(v) for v in x[0, r, :4]])

# 1.2 参数量
print("1.2 全连接 3072->1000 参数:", 3072 * 1000 + 1000)

# 1.2 平移 4 像素:右移,左边空出来的 4 列用 0 填
def shift(t, k):
    out = torch.zeros_like(t)
    out[..., :, k:] = t[..., :, :-k]
    return out

def cos(a, b):
    return F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()

xs = shift(x, 4)
xc, xsc = x - x.mean(), xs - xs.mean()
diff = (x - xs).abs()
print("1.2 原图 vs 右移4: 余弦 %.3f, 去均值余弦 %.3f" % (cos(x, xs), cos(xc, xsc)))
print("1.2 3072 个数里变化>30 的个数:", int((diff > 30).sum()))
print("1.2 平均每个数变了 %.1f" % diff.mean().item())
# 对照:换一张别的猫
y = torch.tensor(X[1]).permute(2, 0, 1).float()
print("1.2 原图 vs 另一只猫: 去均值余弦 %.3f" % cos(xc, y - y.mean()))

# 1.3 手算:5×5 图 × 3×3 竖边核
a = torch.tensor([[0, 0, 9, 9, 9],
                  [0, 0, 9, 9, 9],
                  [0, 0, 9, 9, 9],
                  [0, 0, 0, 9, 9],
                  [0, 0, 0, 9, 9]]).float()
kv = torch.tensor([[-1, 0, 1]] * 3).float()
o = F.conv2d(a[None, None], kv[None, None])[0, 0]
print("1.3 输出 3×3:")
for r in range(3):
    print("   ", [int(v) for v in o[r]])

# 1.5 平移后结果跟着平移:先移再卷 vs 先卷再移
g = x.mean(0, keepdim=True)[None]            # 1×1×32×32 灰度
k = kv[None, None]
f1 = F.conv2d(shift(g, 4), k, padding=1)
f2 = shift(F.conv2d(g, k, padding=1), 4)
inner = (f1 - f2)[..., :, 5:31]              # 去掉左右边缘受填充影响的列
print("1.5 先移再卷 vs 先卷再移, 内部最大差 %.4f" % inner.abs().max().item())
print("1.5 特征图取值范围 %.1f ~ %.1f" % (f2.min().item(), f2.max().item()))
print("1.5 卷积 3 通道 3×3 参数:", 3 * 3 * 3, "+1 偏置")

# 1.6 形状变化
layers = [("卷积 3->16, 3×3, 填充1", nn.Conv2d(3, 16, 3, padding=1)),
          ("卷积 16->16, 3×3, 步长2", nn.Conv2d(16, 16, 3, stride=2, padding=1)),
          ("最大池化 2×2", nn.MaxPool2d(2)),
          ("卷积 16->32, 3×3, 填充1", nn.Conv2d(16, 32, 3, padding=1)),
          ("最大池化 2×2", nn.MaxPool2d(2))]
h = x[None] / 255
print("1.6 输入", tuple(h.shape[1:]))
for name, m in layers:
    h = m(h)
    p = sum(q.numel() for q in m.parameters())
    print("1.6", name, "->", tuple(h.shape[1:]), "参数", p)

# 1.6 手算最大池化 4×4 -> 2×2
m4 = torch.tensor([[1, 3, 2, 0], [5, 2, 1, 1], [0, 1, 7, 2], [2, 4, 3, 6]]).float()
print("1.6 池化输出:", F.max_pool2d(m4[None, None], 2)[0, 0].int().tolist())
