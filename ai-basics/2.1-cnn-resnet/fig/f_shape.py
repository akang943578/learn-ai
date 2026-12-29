"""图 s1_shape(1.6):5 层串起来后的形状变化,方块高度=边长,厚度=通道数。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch
from torch import nn
torch.manual_seed(0)
layers = [("卷积 3→16\n填充 1", nn.Conv2d(3, 16, 3, padding=1)),
          ("卷积 16→16\n步长 2", nn.Conv2d(16, 16, 3, stride=2, padding=1)),
          ("最大池化\n2×2", nn.MaxPool2d(2)),
          ("卷积 16→32\n填充 1", nn.Conv2d(16, 32, 3, padding=1)),
          ("最大池化\n2×2", nn.MaxPool2d(2))]
x = torch.zeros(1, 3, 32, 32)
shapes = [tuple(x.shape[1:])]; params = [None]; names = ["输入"]
for n, l in layers:
    x = l(x); shapes.append(tuple(x.shape[1:])); names.append(n)
    params.append(sum(p.numel() for p in l.parameters()))
print(shapes, params)
fig, ax = plt.subplots(figsize=(15, 7))
ax.set_xlim(0, 15); ax.set_ylim(-1.6, 7.2); ax.axis('off')
S = 4.0 / 32          # 边长 → 高度
T = 0.045             # 通道 → 厚度
cols = [GRAY, BLUE, BLUE, ORG, BLUE, ORG]
xc = [0.9 + i * 2.55 for i in range(6)]
for i, (sh, p, n) in enumerate(zip(shapes, params, names)):
    c, h, w = sh
    H = h * S; D = c * T; y0 = 2.5 - H / 2; x0 = xc[i] - D / 2
    ax.add_patch(Rectangle((x0, y0), D, H, fc=cols[i], ec='#111827', alpha=0.35, lw=1.2))
    dx = dy = H * 0.18
    ax.add_patch(Polygon([(x0, y0 + H), (x0 + dx, y0 + H + dy), (x0 + D + dx, y0 + H + dy), (x0 + D, y0 + H)],
                         fc=cols[i], ec='#111827', alpha=0.2, lw=1))
    ax.add_patch(Polygon([(x0 + D, y0), (x0 + D + dx, y0 + dy), (x0 + D + dx, y0 + H + dy), (x0 + D, y0 + H)],
                         fc=cols[i], ec='#111827', alpha=0.5, lw=1))
    ax.text(xc[i], -0.05, f"{c}×{h}×{w}", ha='center', fontsize=12, weight='bold')
    ax.text(xc[i], -0.6, "参数 —" if p is None else f"参数 {p:,}", ha='center', fontsize=11, color='#374151')
    if i:
        ax.text((xc[i - 1] + xc[i]) / 2 + 0.1, 6.65, n, ha="center", va="center", fontsize=10.5, color=cols[i])
        arr(ax, xc[i - 1] + 0.55, 5.95, xc[i] - 0.45, 5.95)
ax.text(7.5, -1.35, "方块高度表示边长,厚度表示通道数:图越走越小,通道越走越多。蓝色是卷积,橙色是池化(没有参数)",
        ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_shape.png'))
