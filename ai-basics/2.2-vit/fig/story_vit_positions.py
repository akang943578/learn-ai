"""从任意目录运行本脚本，在当前目录生成 story_vit_positions.png。"""

from pathlib import Path

from PIL import Image, ImageOps
from matplotlib.patches import ConnectionPatch

from base import ORG, Rectangle, plt
from chk import chk


image_dir = Path(__file__).resolve().parents[1] / 'img'
fig = plt.figure(figsize=(7.6, 3.7))
grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1], wspace=0.08)
middle = fig.add_subplot(grid[1])
middle.axis('off')
middle.text(0.5, 0.60, '同一个位置向量', transform=middle.transAxes,
            ha='center', va='center', fontsize=14, weight='bold')
middle.text(0.5, 0.40, '原位置表下标 106\n训练好的 768 个数',
            transform=middle.transAxes, ha='center', va='center', fontsize=12)

for panel, name, title, edge in [(0, 'cat', '猫图', 0.16), (2, 'dog', '狗图', 0.84)]:
    ax = fig.add_subplot(grid[panel])
    with Image.open(image_dir / f'{name}.jpg') as photo:
        width, height = photo.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        square = photo.crop((left, top, left + side, top + side))
        ax.imshow(ImageOps.grayscale(square), cmap='gray', vmin=0, vmax=255,
                  extent=(0, 14, 14, 0))
    for boundary in range(1, 14):
        ax.axvline(boundary, color='white', lw=0.5, alpha=0.55)
        ax.axhline(boundary, color='white', lw=0.5, alpha=0.55)
    ax.add_patch(Rectangle((7, 7), 1, 1, fill=False, ec=ORG, lw=2.4))
    ax.set_title(f'{title}的 (7,7)', fontsize=13)
    ax.axis('off')
    start = (8.05 if panel == 0 else 6.95, 7.5)
    arrow = ConnectionPatch(start, (edge, 0.51), 'data', 'axes fraction',
                            axesA=ax, axesB=middle, arrowstyle='-|>',
                            mutation_scale=12, linewidth=1.8, color=ORG)
    fig.add_artist(arrow)

chk(fig)
fig.savefig('story_vit_positions.png')
