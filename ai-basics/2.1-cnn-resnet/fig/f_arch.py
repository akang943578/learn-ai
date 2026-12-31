"""图 s2_arch(2.2):SmallCNN 从输入到 10 个分数的流程,形状由 torch 实跑取得。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch
from torch import nn
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU())
steps = [("卷积块\n3→32", block(3, 32)), ("卷积块\n32→32", block(32, 32)), ("最大池化", nn.MaxPool2d(2)),
         ("卷积块\n32→64", block(32, 64)), ("卷积块\n64→64", block(64, 64)), ("最大池化", nn.MaxPool2d(2)),
         ("卷积块\n64→128", block(64, 128)), ("最大池化", nn.MaxPool2d(2)),
         ("全局平均\n池化+展平", nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())),
         ("全连接\n128→10", nn.Linear(128, 10))]
x = torch.zeros(2, 3, 32, 32)
shapes = ["×".join(map(str, x.shape[1:]))]
for _, l in steps:
    l.eval(); x = l(x); shapes.append("×".join(map(str, x.shape[1:])))
print(shapes)
C = {'卷积块': BLUE, '最大池化': ORG, '全局平均': PUR, '全连接': GREEN}
fig, ax = plt.subplots(figsize=(17, 4.6))
ax.set_xlim(0, 17); ax.set_ylim(0, 4.6); ax.axis('off')
W, G = 1.25, 0.32
ax.text(0.55, 2.35, "输入\n" + shapes[0], ha='center', va='center', fontsize=10.5, weight='bold')
for i, (n, _) in enumerate(steps):
    x0 = 1.3 + i * (W + G)
    c = next(v for k, v in C.items() if n.startswith(k))
    box(ax, x0, 1.75, W, 1.2, n, c, fs=10.5)
    arr(ax, x0 - G + 0.02, 2.35, x0 - 0.02, 2.35)
    ax.text(x0 + W / 2, 1.3, shapes[i + 1], ha='center', va='center', fontsize=10.5, weight='bold', color=c)
ax.text(8.5, 3.85, "蓝框：3×3 卷积（填充 1）→ BatchNorm → ReLU。通道数由卷积块决定；橙框的最大池化只将高、宽减半。",
        ha='center', fontsize=11, color='#374151')
ax.text(8.5, 0.45, "PyTorch 一次输入两张全零图，框下按单张图列出输出形状。特征图按「通道×高×宽」读；最后的 10 个数是 10 类的分数。",
        ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's2_arch.png'))
