"""一行权重怎样算出一个新数。运行：python fig/story_clip_projection.py [输出文件]"""
import argparse
from itertools import combinations
from pathlib import Path

from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

from base import arr, plt


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, nargs='?', default=Path('story_clip_projection.png'))
args = parser.parse_args()

ink = '#182e42'
muted = '#40586a'
blue, pale_blue = '#155e88', '#e7f3fa'
rust, pale_rust = '#964421', '#fff0e7'
fig = plt.figure(figsize=(6, 8.4), dpi=180)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(140, 0))
ax.axis('off')


def label(x, y, text, size=15, color=ink, bold=False, align='left'):
    ax.text(x, y, text, fontsize=size, color=color, weight='bold' if bold else 'normal',
            ha=align, va='center')


def card(x, y, width, height, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, linewidth=0, facecolor=color,
                                boxstyle='round,pad=0,rounding_size=1.5'))


label(5, 5, '视觉投影：768 个数怎样变成 512 个？', 20, bold=True)
label(5, 13, '先手算：3 个输入，2 行手设权重', 17, bold=True)
card(5, 19, 90, 9, '#edf1f3')
label(50, 23.5, '两行权重都用同一组输入：（1，2，3）', 15, align='center')

# 每张卡内从上往下对齐输入与权重，末行从左往右读出三个乘积之和。
for x, row_name, weights, products, total, color, pale in [
        (5, '第一行', (1, 1, 0), (1, 2, 0), 3, blue, pale_blue),
        (52, '第二行', (0, '−1', 2), (0, '−2', 6), 4, rust, pale_rust)]:
    arr(ax, x + 21.5, 28.2, x + 21.5, 31.7, color)
    card(x, 32, 43, 39, pale)
    label(x + 3, 36.5, row_name, 17, color, bold=True)
    label(x + 3, 44, '输入', 14)
    label(x + 3, 51, '权重', 14)
    label(x + 3, 59, '乘积', 14)
    for col, (value, weight, product) in enumerate(zip((1, 2, 3), weights, products)):
        pos = x + 18 + col * 10
        for y, number in [(44, value), (51, weight), (59, product)]:
            label(pos, y, str(number), 17, color, align='center')
    ax.plot([x + 3, x + 40], [55, 55], color=color, lw=1)
    label(x + 21.5, 66.5, f'加起来 = {total}', 17, color, bold=True, align='center')

label(5, 78, '再把（3，4）除以它的长度', 17, bold=True)
label(5, 84.5, '长度 = √(3² + 4²) = 5，得到（0.6，0.8）', 16)
for x, expression, color, pale in [(5, '3 ÷ 5 = 0.6', blue, pale_blue),
                                   (52, '4 ÷ 5 = 0.8', rust, pale_rust)]:
    card(x, 89, 43, 8, pale)
    label(x + 21.5, 93, expression, 17, color, bold=True, align='center')

ax.plot([5, 95], [101, 101], color='#bbc8cf', lw=1)
label(5, 107, '实际 CLIP：每行权重由训练学得', 17, bold=True)
label(5, 114, '每行都与图像编码器输出的 768 个数逐项相乘再求和。', 13.5, muted)
for y, index, color, pale in [(121, 0, blue, pale_blue), (129, 511, rust, pale_rust)]:
    card(5, y - 3, 90, 6, pale)
    label(50, y, f'第 {index} 行的 768 个权重  →  输出第 {index} 项', 14.5, color, align='center')
label(5, 136.5, '从 0 数到 511，共 512 个新数，再一起除以向量长度。', 13.5)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
         if t.get_visible() and t.get_text().strip()]
for text, box in boxes:
    if not (fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)):
        raise ValueError(f'文字越界：{text}')
for (left, left_box), (right, right_box) in combinations(boxes, 2):
    if left_box.overlaps(right_box):
        raise ValueError(f'文字重叠：{left} / {right}')
print(f'已检查 {len(boxes)} 段文字：无越界、无重叠。')
with plt.rc_context({'savefig.bbox': None}):
    fig.savefig(args.output, dpi=fig.dpi)
plt.close(fig)
