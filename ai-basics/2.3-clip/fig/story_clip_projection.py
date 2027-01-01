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
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 128), ylim=(72, 0))
ax.axis('off')


def label(x, y, text, size=15, color=ink, bold=False, align='left'):
    ax.text(x, y, text, fontsize=size, color=color, weight='bold' if bold else 'normal',
            ha=align, va='center')


def card(x, y, width, height, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, linewidth=0, facecolor=color,
                                boxstyle='round,pad=0,rounding_size=1.5'))


label(4, 4.6, '视觉投影：768 个数怎样变成 512 个？', 25, bold=True)

card(4, 9, 120, 7.5, '#edf1f3')
label(64, 12.75, '手算示例：两行权重共用输入 (1, 2, 3)', 21, bold=True, align='center')
for x, row, weights, calculation, color, pale in [
        (4, '第一行', '(1, 1, 0)', '1×1 + 2×1 + 3×0 = 3', blue, pale_blue),
        (66, '第二行', '(0, −1, 2)', '1×0 + 2×(−1) + 3×2 = 4', rust, pale_rust)]:
    center = x + 29
    arr(ax, center, 16.6, center, 20, color)
    card(x, 20, 58, 14, pale)
    label(center, 23.9, f'{row}权重  {weights}', 18, color, align='center')
    label(center, 29.9, calculation, 24, color, bold=True, align='center')

card(4, 36, 120, 10, ink)
label(8, 41, '投影输出  (3, 4)', 23, 'white', bold=True)
label(59, 41, '长度 √(3² + 4²) = 5', 18, 'white', align='center')
label(120, 41, '÷ 5 → 归一化  (0.6, 0.8)', 22, 'white', bold=True, align='right')

label(4, 50.8, '实际 CLIP', 20, bold=True)
label(27, 50.8, '每一行都用同一组 768 个输入，与训练学得的权重逐项相乘再求和。', 16, muted)
for x, index, color, pale in [(4, 0, blue, pale_blue), (66, 511, rust, pale_rust)]:
    card(x, 55, 58, 8, pale)
    label(x + 29, 59, f'第 {index} 行：768 个权重 → 第 {index} 项', 17, color, align='center')
label(64, 67.2, '从第 0 行到第 511 行，共输出 512 个数，再一起除以向量长度。', 18, bold=True, align='center')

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
