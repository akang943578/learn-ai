"""画 3.3 的四块示例（权重为手设值）。运行：python story_vit_attention.py 输出.png"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from chk import chk

plt.rcParams['font.family'] = 'Noto Sans CJK JP'
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
fig.subplots_adjust(left=.02, right=.98, top=.98, bottom=.02)
ax.set(xlim=(0, 10), ylim=(0, 5))
ax.axis('off')
ink = '#19344b'
colors = ['#e8e6eb', '#fff2db', '#fce3b5', '#facd92', '#efaa60']
values = ['0.10', '0.15', '0.20', '0.25', '0.30']


def cell(x, y, index):
    box = FancyBboxPatch((x, y), 1.33, .77, boxstyle='round,pad=.02,rounding_size=.06',
                         facecolor=colors[index], edgecolor='#9b8b7a', linewidth=.8)
    ax.add_patch(box)
    name = '[CLS]' if index == 0 else f'块 {index - 1}'
    ax.text(x + .665, y + .51, name, ha='center', va='center', color=ink, fontsize=11)
    ax.text(x + .665, y + .21, values[index], ha='center', va='center', color=ink, fontsize=12)


ax.text(.35, 4.57, '如果照片只有四块：[CLS] 的一行要怎样画回图上？', color=ink, fontsize=17, weight='bold')
ax.text(.35, 4.07, '一行五个来源，手设权重相加为 1', color=ink, fontsize=12)
for index in range(5):
    cell(.42 + 1.65 * index, 3.02, index)
ax.text(.42, 2.52, '第一个数属于 [CLS] 自己，没有对应的图块。', fontsize=12, color=ink)
ax.text(.42, 1.68, '留下块 0 至块 3', fontsize=14, weight='bold', color=ink)
ax.text(.42, 1.15, '每行放两块，保留原数值。', fontsize=12, color=ink)
ax.annotate('', xy=(5.08, 1.4), xytext=(4.05, 1.4), arrowprops={'arrowstyle': '->', 'color': ink, 'lw': 2})
for index in range(4):
    row, col = divmod(index, 2)
    cell(5.35 + 1.43 * col, 1.42 - .87 * row, index + 1)
chk(fig)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'story_vit_attention.png')
