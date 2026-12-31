"""用 SmallCNN 训练三轮后的第一层第一个核作图：python story_learned_kernel.py [输出目录]。"""
import argparse
import json
from pathlib import Path

import numpy as np
from base import Rectangle, plt
from chk import chk


def draw():
    chapter = Path(__file__).resolve().parents[1]
    params = json.loads((chapter / 'story_first_kernel.json').read_text())
    weight = np.array(params['weight'])  # 输出核已固定，剩余维度为 RGB、行、列
    cat = np.load(chapter / 'cats.npy')[0]
    rgb = (cat / 255 - params['mean']) / params['std']
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    response = np.einsum('hwcij,cij->hw', windows, weight) + params['bias']

    fig = plt.figure(figsize=(8, 6.4))
    fig.text(.5, .95, '同一个卷积核里的三组权重', ha='center', fontsize=18, weight='bold')
    for i, channel in enumerate(['红通道', '绿通道', '蓝通道']):
        ax = fig.add_axes([.11 + .29 * i, .63, .2, .21])
        ax.imshow(weight[i], cmap='RdBu_r', vmin=-.25, vmax=.25, interpolation='nearest')
        ax.set_title(channel)
        ax.set(xticks=[], yticks=[])
        ax.axis('off')
    fig.text(.5, .566, '三图同一色标：蓝为负权重，白为零，红为正权重（范围 ±0.25）', ha='center')
    row = col = 15  # 正文按 1 起算，第 16 行第 16 列
    for left, title, data, style, size in [
        (.11, '测试猫照', cat, {}, 3),
        (.56, '这个核的响应', response, dict(cmap='gray', vmin=-1.7, vmax=1.7), 1),
    ]:
        ax = fig.add_axes([left, .14, .33, .33])
        ax.imshow(data, interpolation='nearest', **style)
        ax.set_title(title)
        ax.set(xticks=[], yticks=[])
        ax.axis('off')
        ax.add_patch(Rectangle((col-size/2, row-size/2), size, size, fill=False,
                               edgecolor='#ffda00', linewidth=1.4))
    fig.text(.275, .075, '黄框：3 × 3 像素', ha='center')
    fig.text(.725, .075, f'黄框：{response[row,col]:.3f}（越亮分数越高）', ha='center')
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=Path.cwd())
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    fig = draw()
    chk(fig)
    fig.savefig(output / 'story_learned_kernel.png')
    plt.close(fig)
