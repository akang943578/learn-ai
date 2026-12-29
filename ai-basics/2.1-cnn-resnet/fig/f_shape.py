"""图 11：通道张数和每张表的大小。可选命令行参数为 PNG 输出路径。"""
import sys
from pathlib import Path

from base import BLUE, ORG, Rectangle, plt
from chk import chk
import torch
from torch import nn

torch.manual_seed(0)
layers = [("卷积 1（3×3，填充 1）", nn.Conv2d(3, 16, 3, padding=1)),
          ("卷积 2（3×3，填充 1，步长 2）", nn.Conv2d(16, 16, 3, stride=2, padding=1)),
          ("最大池化（2×2）", nn.MaxPool2d(2)),
          ("卷积 3（3×3，填充 1）", nn.Conv2d(16, 32, 3, padding=1)),
          ("最大池化（2×2）", nn.MaxPool2d(2))]
x = torch.zeros(1, 3, 32, 32)
shapes = [tuple(x.shape[1:])]
params = [None]
for name, layer in layers:
    x = layer(x)
    shapes.append(tuple(x.shape[1:]))
    params.append(sum(p.numel() for p in layer.parameters()))
print(shapes, params)

fig, ax = plt.subplots(figsize=(14, 9))
ax.set(xlim=(0, 14), ylim=(0, 9), aspect='equal')
ax.axis('off')
fig.subplots_adjust(left=.025, right=.975, bottom=.02, top=.98)
ink = '#172d49'


def label(x, y, text, size=14, color=ink, weight='normal', align='center'):
    ax.text(x, y, text, fontsize=size, color=color, weight=weight, ha=align, va='center')


def sample(x, y, title, color, values):
    """画一张表的 2×2 局部，格子的数值仅作示例。"""
    label(x, y + .64, title, 12, color)
    ax.add_patch(Rectangle((x - .42, y - .42), .84, .84, fc=color, alpha=.13))
    for i, value in enumerate(values):
        label(x + (i % 2 - .5) * .42, y + (.5 - i // 2) * .42, str(value), 12, color)
    for k in (-.42, 0, .42):
        ax.plot([x + k] * 2, [y - .42, y + .42], color=color, lw=.7)
        ax.plot([x - .42, x + .42], [y + k] * 2, color=color, lw=.7)


label(.1, 8.64, '一个通道就是一张数表，每个位置有一个数', 23, weight='bold', align='left')
label(.1, 8.12, '图中只画每张表的 2×2 局部。格内为示例值；箭头读作「输入张数 → 输出张数」。', 14, align='left')
centers = [2.05, 7, 11.95]
for center, heading in zip(centers, ['输入：RGB 彩图', '卷积 1：16 张分数表', '卷积 2：16 张新分数表']):
    label(center, 7.45, heading, 17, weight='bold')
for i, (title, color, values) in enumerate([
        ('红', '#ae3038', [8, 5, 2, 6]), ('绿', '#15734d', [4, 9, 1, 3]),
        ('蓝', '#235fa7', [3, 2, 7, 5])]):
    sample(centers[0] + (i - 1) * 1.05, 6.18, title, color, values)
for center, color, first, last in [(7, BLUE, [2, 0, 4, 1], [0, 5, 2, 3]),
                                    (11.95, '#754391', [1, 6, 3, 2], [4, 1, 0, 5])]:
    sample(center - .85, 6.18, '第 1 张', color, first)
    label(center, 6.18, '…', 19, color)
    sample(center + .85, 6.18, '第 16 张', color, last)
for x, change in [(4.53, '3 → 16'), (9.47, '16 → 16')]:
    label(x, 6.65, change, 16, BLUE, 'bold')
    ax.annotate('', (x + .67, 6.18), (x - .67, 6.18), arrowprops=dict(arrowstyle='-|>', lw=2, color=BLUE))
for center, (c, h, w), detail in zip(centers, shapes, [
        '每格记录该位置一种颜色的强度。',
        '16 个卷积核，每个都读全部 3 张，\n各算出 1 张分数表。',
        '另有 16 个核，每个都读全部 16 张。\n步长为 2，各产 1 张更小的新表。']):
    label(center, 5.39, f'{c} 张　｜　每张 {h}×{w}', 16, weight='bold')
    label(center, 4.76, detail, 13)

label(.1, 3.95, '沿着五层往下读', 18, weight='bold', align='left')
columns = [.3, 6.25, 9.6, 12.65]
for row in range(len(shapes)):
    y = 3.37 - row * .55
    background = '#f1f5f9' if row % 2 else 'white'
    ax.add_patch(Rectangle((.1, y - .26), 13.8, .52, fc=background if row else '#deebf7'))
    if row == 0:
        cells = ['这一层做什么', '输入张数 → 输出张数', '每张输出的大小', '参数量']
    else:
        c, h, w = shapes[row]
        cells = [layers[row - 1][0], f'{shapes[row - 1][0]} → {c}', f'{h}×{w}', f'{params[row]:,}']
    for col, (x, text) in enumerate(zip(columns, cells)):
        label(x, y, text, 14, ORG if col == 0 and '池化' in text else ink,
              'bold' if row == 0 else 'normal', 'left' if col == 0 else 'center')
chk(fig)
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('s1_shape.png')
fig.savefig(output)
