"""两路各自编码，最后才比较。运行：python fig/story_clip_towers.py [输出文件]"""
import argparse
from pathlib import Path

from base import arr, box, plt
from chk import chk


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, nargs='?', default=Path('story_clip_towers.png'))
args = parser.parse_args()

fig, ax = plt.subplots(figsize=(10.3, 3.5))
ax.set(xlim=(0, 11), ylim=(0, 4.15))
ax.axis('off')
for x, label in [(1.05, '输入'), (3.55, '编码：概括内容'),
                 (6.72, '投影，再除以向量长度'), (9.91, '比较方向')]:
    ax.text(x, 3.88, label, ha='center', va='center', fontsize=12, weight='bold')

for y, color, source, encoder, result in [
        (2.85, '#266593', '一张照片', '图像编码器\n输出 768 个数', '图像向量'),
        (1.30, '#ac5629', '一句英文', '文本编码器\n输出 512 个数', '句子向量')]:
    box(ax, .13, y-.40, 1.85, .80, source, color, fs=13)
    arr(ax, 2.00, y, 2.47, y, color)
    box(ax, 2.49, y-.49, 2.12, .98, encoder, color, fs=12)
    arr(ax, 4.63, y, 5.17, y, color)
    box(ax, 5.20, y-.49, 3.07, .98, result+'\n512 个数，长度为 1', color, fs=12)
    arr(ax, 8.30, y, 9.02, 2.08+(y-2.08)*.38, color)

box(ax, 9.04, 1.55, 1.76, 1.06, '得到一个分数\n余弦相似度', '#397660', fs=12)
ax.text(5.5, .24, '换一句英文：重算下路，上路的照片向量仍然可用。',
        ha='center', va='center', fontsize=12)
chk(fig)
fig.savefig(args.output, dpi=160)
plt.close(fig)
