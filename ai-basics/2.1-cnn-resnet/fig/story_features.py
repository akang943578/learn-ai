"""Generate the middle section's worked examples: python story_features.py [output_directory]."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from numpy.lib.stride_tricks import sliding_window_view


plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
INK = '#193047'
TEAL = '#08685f'
WARM = '#a94d13'


def sheet(title, height=5.2):
    fig, ax = plt.subplots(figsize=(10, height), dpi=140)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 10), ylim=(0, height), aspect='equal')
    ax.axis('off')
    label(ax, 5, height - .37, title, 19, bold=True)
    return fig, ax


def label(ax, x, y, value, size=14, color=INK, bold=False):
    ax.text(x, y, value, ha='center', va='center', fontsize=size,
            weight='bold' if bold else 'normal', color=color)


def grid(ax, x, y, values, step, accent='#ccede7', select=None):
    """Draw top to bottom from the upper left; select is a highlighted (row, col)."""
    for (row, col), value in np.ndenumerate(values):
        xx, yy = x + col*step, y - (row+1)*step
        marked = select == (row, col)
        ax.add_patch(Rectangle((xx, yy), step, step,
                               facecolor=accent if value else '#f5f7fa',
                               edgecolor=WARM if marked else '#97a7b5',
                               lw=2.5 if marked else .7, zorder=2 if marked else 1))
        label(ax, xx+step/2, yy+step/2, str(value), 13, WARM if marked else INK, marked)


def save(fig, directory, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        for old, other in bounds:
            if box.overlaps(old):
                raise ValueError(f'{name}: {other} overlaps {text.get_text()}')
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            raise ValueError(f'{name}: {text.get_text()} outside canvas')
        bounds.append((box, text.get_text()))
    fig.savefig(directory / f'{name}.png', facecolor='white')
    print(f'{name}: {len(bounds)} text labels, no overlap or clipping')
    plt.close(fig)


def rgb(directory):
    planes = np.array([[[1, 4], [1, 4]], [[1, 2], [1, 2]], [[2, 2], [2, 2]]])
    fig, ax = sheet('同一块彩色小窗，交给两把不同的核')
    for i, (name, color) in enumerate(zip(['红', '绿', '蓝'], ['#fce0da', '#d5ecdd', '#dceafb'])):
        x = 2.5 + 2.4*i
        label(ax, x+.51, 4.22, name+'通道', 14, bold=True)
        grid(ax, x, 3.94, planes[i], .51, color)
    horizontal = planes[:, 0, 1] - planes[:, 0, 0]
    vertical = planes[:, 1, 0] - planes[:, 0, 0]
    for y, title, rule, values in [(2.34, '核甲', '上排：右减左', horizontal),
                                   (1.27, '核乙', '左列：下减上', vertical)]:
        label(ax, 1.24, y, title, 16, TEAL, True)
        label(ax, 1.24, y-.37, rule, 12)
        for i, value in enumerate(values):
            label(ax, 3.01+2.4*i, y, str(value), 17)
            label(ax, 4.21+2.4*i, y, '+' if i<2 else '=', 16)
        label(ax, 9.52, y, str(values.sum()), 20, TEAL, True)
    label(ax, 5, .32, '两行各得到一个位置的分数；窗口挪遍全图，就分别填满两张表。', 13)
    assert [horizontal.sum(), vertical.sum()] == [4, 0]
    save(fig, directory, 'story_rgb')


def corner(directory):
    fig, ax = sheet('两条方向不同的边，能拼出一个亮角吗？', 6.0)
    image = np.zeros((5, 5), dtype=int)
    image[2:, 2:] = 1
    stripe = np.tile(image[-1], (5, 1))
    for i, (caption, pixels) in enumerate([('亮角', image), ('直边', stripe)]):
        y = 4.7 - i*2.1
        label(ax, .53, y-.78, caption, 13, bold=True)
        grid(ax, 1.05, y, pixels, .32)
        window = sliding_window_view(pixels, (3, 3))
        right = np.maximum(0, window[:, :, 1, 1] - window[:, :, 1, 0])
        down = np.maximum(0, window[:, :, 1, 1] - window[:, :, 0, 1])
        grid(ax, 3.48, y-.08, right, .47, select=(2, 1))
        grid(ax, 5.78, y-.08, down, .47, select=(1, 2))
        first, second = right[2, 1], down[1, 2]
        result = max(0, first+second-1)
        assert result == 1-i
        label(ax, 8.75, y-.53, f'{first} + {second} − 1', 17)
        label(ax, 8.75, y-1.05, f'留下 {result}', 17, TEAL, True)
    for x, title in [(1.85, '原图'), (4.18, '右比左亮'), (6.48, '下比上亮'), (8.75, '第二层')]:
        label(ax, x, 5.12, title, 15, bold=True)
    label(ax, 5, .42, '第二层在两张表里各挑一格（橙框）；只有两格都是 1，减 1 后才有正分。', 13)
    save(fig, directory, 'story_corner')


def classify(directory):
    fig, ax = sheet('从两张响应图，算到整图的两个分数', 6.1)
    inputs = np.array([[[0,4,0,1],[1,0,2,0],[2,0,0,0],[0,1,0,0]],
                       [[0,0,2,1],[0,0,0,0],[0,0,0,2],[0,0,1,0]]])
    for x, title in [(1.7, '响应图'), (4.15, '每块取最大'), (6.10, '整张取平均'), (8.45, '分类打分')]:
        label(ax, x, 5.22, title, 14, bold=True)
    means = []
    for i, values in enumerate(inputs):
        y = 4.68 - 2.14*i
        label(ax, .47, y-.74, '甲乙'[i], 16, bold=True)
        grid(ax, 1, y, values, .36)
        for delta in (0, 1):
            for col in (0, 1):
                ax.add_patch(Rectangle((1+col*.72, y-(delta+1)*.72), .72, .72,
                                       fill=False, edgecolor=TEAL, lw=2))
        pooled = values.reshape(2,2,2,2).max(axis=(1,3))
        grid(ax, 3.61, y-.19, pooled, .54)
        mean = pooled.mean()
        means.append(mean)
        label(ax, 6.10, y-.73, f'{mean:g}', 21, TEAL, True)
        for x in (2.87, 5.18):
            label(ax, x, y-.73, '→', 18)
    scores = np.array([[2, -1], [-1, 2]]) @ means
    assert list(means) == [2, 1] and list(scores) == [3, 0]
    ax.plot([6.85,6.85], [.86,4.83], color='#b3beca', lw=1)
    label(ax, 8.43, 4.10, '猫', 17, TEAL, True)
    label(ax, 8.43, 3.61, '2 × 2 − 1 = 3', 16)
    label(ax, 8.43, 2.10, '汽车', 17, bold=True)
    label(ax, 8.43, 1.61, '2 × 1 − 2 = 0', 16)
    label(ax, 5, .43, '右侧每一类都用到甲、乙两个平均数；本例的分类权重是手设的。', 13)
    save(fig, directory, 'story_scores')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_directory', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    destination = parser.parse_args().output_directory
    destination.mkdir(exist_ok=True, parents=True)
    for draw in (rgb, corner, classify):
        draw(destination)
