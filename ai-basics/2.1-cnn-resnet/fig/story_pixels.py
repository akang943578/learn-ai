"""生成第一幕的手算图：python story_pixels.py [输出目录]。"""
import argparse
from pathlib import Path

import numpy as np
from base import BLUE, GRAY, ORG, PUR, Rectangle, arr, box, plt
from chk import chk


def canvas(height):
    fig, ax = plt.subplots(figsize=(9, height * 0.78))
    ax.set(xlim=(0, 12), ylim=(0, height))
    ax.axis('off')
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.03, top=0.97)
    return fig, ax


def label(ax, x, y, text, color='#17263a', size=13):
    ax.text(x, y, text, ha='center', va='center', color=color, fontsize=size)


def neuron():
    fig, ax = canvas(3.6)
    for y, pixel, weight, product, position, color in [
        (2.45, 2, 0.5, 1, '第 1 格', BLUE), (0.67, 3, 2, 6, '第 2 格', ORG)
    ]:
        label(ax, 0.65, y + 0.25, position)
        box(ax, 1.45, y - 0.1, 0.85, 0.7, str(pixel), color, 16)
        label(ax, 3.46, y + 0.61, f'权重 {weight}', color)
        arr(ax, 2.36, y + 0.25, 4.60, y + 0.25, color)
        box(ax, 4.65, y - 0.1, 1.10, 0.7, str(product), color, 16)
        arr(ax, 5.82, y + 0.25, 6.9, 1.84, color)
    box(ax, 7, 1.48, 2.35, 0.72, '1 + 6 + 1', PUR, 16)
    label(ax, 8.18, 0.75, '末项是偏置 +1', PUR)
    arr(ax, 9.42, 1.84, 10.45, 1.84)
    box(ax, 10.52, 1.48, 1.1, 0.72, '8', PUR, 18)
    label(ax, 11.07, 2.64, '分数')
    return fig


def sliding():
    fig, ax = canvas(4.45)
    pixels = [2, 3, 3, 7, 7, 2]
    colors = {2: '#364152', 3: '#616e80', 7: '#edf2f7'}
    for row, start in enumerate([0, 2, 4]):
        y = 3.42 - row * 1.03
        label(ax, 1.05, y + 0.34, f'第 {start+1} 个窗口')
        for col, value in enumerate(pixels):
            x = 2.25 + 0.96 * col
            ax.add_patch(Rectangle((x, y), 0.96, 0.68, facecolor=colors[value],
                                   edgecolor='white'))
            label(ax, x + 0.48, y + 0.34, str(value), 'white' if value < 7 else '#17263a')
        ax.add_patch(Rectangle((2.25 + start * 0.96, y), 1.92, 0.68, fill=False,
                               edgecolor=ORG, linewidth=3))
        left, right = pixels[start:start+2]
        label(ax, 10.0, y + 0.34, f'{right} − {left} = {right-left:+d}', ORG, 16)
    scores = np.diff(pixels)
    label(ax, 6, 0.48, '五个相邻位置的分数：   ' + '     '.join(
        f'{n:+d}' if n else '0' for n in scores), BLUE, 15)
    return fig


def training():
    fig, ax = canvas(4.5)
    images = np.array([[0, 1], [1, 0]])
    targets = np.array([1, -1])
    initial = np.zeros(2)
    gradient = images.T @ (images @ initial - targets) / len(targets)
    updated = initial - gradient
    for x, title in [(1.70, '训练图'), (4.30, '目标分数'), (7.25, '两权重都是 0'),
                     (10.35, '左 −0.5，右 +0.5')]:
        label(ax, x, 3.97, title)
    for i, (pixels, target) in enumerate(zip(images, targets)):
        y = 2.72 - i * 1.12
        for j, value in enumerate(pixels):
            x = 0.74 + j * 0.96
            ax.add_patch(Rectangle((x, y-0.37), 0.96, 0.74,
                                   facecolor='white' if value else '#273547', edgecolor=GRAY))
            label(ax, x+0.48, y, str(value), '#17263a' if value else 'white', 15)
        label(ax, 4.3, y, f'{target:+d}', size=16)
        label(ax, 7.25, y, f'{pixels @ initial:g}', size=16)
        arr(ax, 8.05, y, 9.35, y, PUR)
        label(ax, 10.35, y, f'{pixels @ updated:+g}', PUR, 16)
    label(ax, 4.30, 0.49, '平均损失', BLUE)
    for x, weights in [(7.25, initial), (10.35, updated)]:
        loss = ((images @ weights - targets)**2).mean() / 2
        label(ax, x, 0.49, f'{loss:g}', BLUE, 16)
    arr(ax, 8.05, 0.49, 9.35, 0.49, BLUE)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=Path.cwd())
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    for name, draw in [('story_neuron', neuron), ('story_sliding', sliding),
                       ('story_training', training)]:
        fig = draw()
        print(name, end='：')
        chk(fig)
        fig.savefig(output / f'{name}.png')
        plt.close(fig)
