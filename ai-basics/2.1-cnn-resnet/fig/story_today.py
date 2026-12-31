"""分类与检测、两种空间通信路径示意。运行 python story_today.py [输出目录]。"""
import argparse
from pathlib import Path

from matplotlib.patches import Arc, Ellipse, Polygon, Rectangle
from matplotlib.transforms import Affine2D

from base import plt
from chk import chk


def draw_cat(ax, x, y, size, coat):
    transform = Affine2D().scale(size).translate(x, y) + ax.transData
    ink = '#453a38'
    pieces = [
        Arc((0.55, 0.53), 0.65, 0.8, theta1=235, theta2=430,
            edgecolor=coat, linewidth=5 * size),
        Ellipse((0, 0.47), 1.08, 0.9, facecolor=coat),
        Polygon([(-0.52, 1.0), (-0.48, 1.68), (-0.06, 1.36)], facecolor=coat),
        Polygon([(0.52, 1.0), (0.48, 1.68), (0.06, 1.36)], facecolor=coat),
        Ellipse((0, 1.08), 1.12, 0.85, facecolor=coat),
        Ellipse((-0.20, 1.12), 0.07, 0.11, facecolor=ink),
        Ellipse((0.20, 1.12), 0.07, 0.11, facecolor=ink),
        Polygon([(-0.075, 1), (0.075, 1), (0, 0.91)], facecolor=ink),
    ]
    for piece in pieces:
        piece.set_transform(transform)
        ax.add_patch(piece)


def draw_scene(ax, with_boxes):
    ax.set(xlim=(0, 5), ylim=(0, 3), aspect='equal', xticks=[], yticks=[])
    ax.set_facecolor('#edf4f5')
    ax.axhspan(0, 0.78, color='#d8e4d7')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x, y, size, coat in [(1.28, 0.38, 1.21, '#cc8750'),
                              (3.71, 0.66, 0.71, '#8394a7')]:
        draw_cat(ax, x, y, size, coat)
        if with_boxes:
            ax.add_patch(Rectangle((x - 0.65 * size, y - 0.08 * size),
                                   1.61 * size, 1.87 * size, fill=False,
                                   linewidth=2, edgecolor='#007475'))


def draw_routes(directory):
    ink, highlight = '#244253', '#007475'
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9))
    fig.subplots_adjust(left=.04, right=.98, bottom=.13, top=.84, wspace=.16)

    def grid_row(ax, height, label, selected):
        ax.text(.35, height, label, ha='right', va='center', color=ink, fontsize=11)
        for position in range(1, 6):
            active = position == selected
            ax.add_patch(Rectangle((position - .43, height - .20), .86, .40,
                                   facecolor=highlight if active else '#eef4f5',
                                   edgecolor=highlight if active else '#bdcdd0'))
            ax.text(position, height, str(position), ha='center', va='center',
                    color='white' if active else ink, fontsize=11)

    def arrow(ax, start, end, active=True):
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='-|>', shrinkA=1, shrinkB=1,
                                    color=highlight if active else '#a7b8bf',
                                    lw=2.1 if active else 1, mutation_scale=12))

    for ax, title in zip(axes, ['三格卷积窗口：至少四层', '全局自注意力：一层可达']):
        ax.set(xlim=(-.8, 5.52), ylim=(-.48, 4.83), xticks=[], yticks=[])
        ax.axis('off')
        ax.set_title(title, color=ink, fontsize=15, pad=7)
        ax.text(1, 4.55, '胡须', ha='center', va='center', color=ink, fontsize=12)
        ax.text(5, 4.55, '耳朵', ha='center', va='center', color=ink, fontsize=12)

    local, attention = axes
    for layer in range(5):
        grid_row(local, 4 - layer, f'第 {layer} 层' if layer else '输入', 5 - layer)
        if layer < 4:
            arrow(local, (5 - layer, 3.78 - layer), (4 - layer, 3.22 - layer))

    grid_row(attention, 4, '输入', 5)
    grid_row(attention, 1.65, '第 1 层', 1)
    for position in range(1, 6):
        arrow(attention, (position, 3.78), (1 + .10 * (position - 3), 1.87),
              active=position == 5)
    attention.text(2.8, .6, '只画第 1 格接收的五路输入。\n箭头表示可以传递，不表示权重大小。',
                   ha='center', va='center', color=ink, fontsize=11.5)
    fig.text(.5, .045, '横向是图块的位置，从上往下是层数。绿色追踪第 5 格的信息怎样到达第 1 格。',
             ha='center', color=ink, fontsize=12)
    chk(fig)
    fig.savefig(directory / 'story_routes.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path('.'))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.20, wspace=0.10)
    for ax, title, answer, boxes in zip(
        axes, ['分类：图里是什么动物？', '检测：每只动物在哪里？'],
        ['整张图一个标签：猫', '每只猫各有一个框'], [False, True]
    ):
        draw_scene(ax, boxes)
        ax.set_title(title, pad=8, fontsize=15, color='#244253')
        ax.text(0.5, -0.1, answer, transform=ax.transAxes, ha='center', va='top',
                fontsize=13, color='#244253')
    chk(fig)
    fig.savefig(args.directory / 'story_today.png')
    plt.close(fig)
    draw_routes(args.directory)


if __name__ == '__main__':
    main()
