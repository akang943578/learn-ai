"""Draw shared-weight feedback: python story_feedback.py [output_directory]."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from story_features import INK, TEAL, WARM, label, save


def draw(directory):
    pixels = [0, 1, 2]
    windows = list(zip(pixels, pixels[1:]))
    weights = [1, 1.1]
    target = 3
    responses = [[-left + weight * right for weight in weights] for left, right in windows]
    scores = [sum(pair) for pair in zip(*responses)]
    losses = [(score - target) ** 2 / 2 for score in scores]

    fig, ax = plt.subplots(figsize=(11.6, 4.8), dpi=145)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 11.6), ylim=(0, 4.8), aspect='equal')
    ax.axis('off')
    label(ax, 5.8, 4.42, '一个权重用两次，两条路都连到整图损失', 19, bold=True)
    label(ax, 5.8, 3.92, f'输入像素 {pixels}　｜　青色实线：算分　　橙色虚线：传回梯度', 13)

    def node(x, y, title, values):
        ax.add_patch(FancyBboxPatch((x-1.02, y-.45), 2.04, .90,
                                    boxstyle='round,pad=0.04,rounding_size=0.1',
                                    edgecolor='#a0c6c2', facecolor='#edf7f5'))
        label(ax, x, y+.18, title, 13, INK)
        before, after = values
        label(ax, x, y-.19, f'{before:g} → {after:g}', 16, TEAL, True)

    def connect(start, end):
        for returning in (False, True):
            offset = -.11 if returning else .11
            a, b = (end, start) if returning else (start, end)
            ax.annotate('', xy=(b[0], b[1]+offset), xytext=(a[0], a[1]+offset),
                        arrowprops=dict(arrowstyle='-|>', color=WARM if returning else TEAL,
                                        linestyle='--' if returning else '-', lw=1.7,
                                        mutation_scale=14))

    center = 2.12
    node(1.36, center, '共享权重 w', weights)
    for (left, right), y, values in zip(windows, (2.99, 1.25), responses):
        node(4.5, y, f'窗口 [{left}, {right}]', values)
        connect((2.44, center), (3.42, y))
        connect((5.58, y), (6.62, center))
    node(7.7, center, '相加：整图得分', scores)
    node(10.30, center, f'损失（目标 {target}）', losses)
    connect((8.78, center), (9.22, center))
    label(ax, 5.8, .40, '框内左、右两个数，是同一个 w 调整前、后的结果。', 13)
    save(fig, directory, 'story_label_feedback')
    print('窗口', responses, '整图', scores, '损失', [round(loss, 6) for loss in losses])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_directory', type=Path, nargs='?', default=Path.cwd())
    directory = parser.parse_args().output_directory
    directory.mkdir(parents=True, exist_ok=True)
    draw(directory)
