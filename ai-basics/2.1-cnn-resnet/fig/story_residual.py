"""画残差近路和八轮训练对照。用法：python story_residual.py [输出目录]。"""
import argparse
import json
from pathlib import Path

from base import arr, box, plt
from chk import chk


INK = '#19324a'
TEAL = '#087f78'
SLATE = '#5a7186'


def save(fig, output, name):
    print(name, end='：')
    chk(fig)
    fig.savefig(output / (name + '.png'), pad_inches=0.12)
    plt.close(fig)


def block_example(output):
    fig, ax = plt.subplots(figsize=(8.3, 4.3))
    ax.set(xlim=(0, 10), ylim=(0, 5.4))
    ax.axis('off')
    ax.text(.2, 5.0, '同一格数从 8 变到 10，卷积要算出多少？', fontsize=18, color=INK)
    for y, label, learned, result in [(3.48, '普通块', '卷积算出 10', '10'),
                                      (1.23, '残差块', '卷积算出 2', '8 + 2 = 10')]:
        ax.text(.2, y+.35, label, va='center', fontsize=14, weight='bold', color=INK)
        box(ax, 1.65, y, .9, .7, '8', SLATE, 15)
        box(ax, 3.65, y, 2.45, .7, learned, SLATE, 14)
        box(ax, 7.15, y, 2.55, .7, result, INK, 15)
        arr(ax, 2.55, y+.35, 3.64, y+.35, SLATE)
        arr(ax, 6.10, y+.35, 7.14, y+.35, SLATE)
    ax.plot([2.1, 2.1, 8.43], [1.94, 2.62, 2.62], lw=2.6, color=TEAL)
    arr(ax, 8.43, 2.64, 8.43, 1.94, TEAL)
    ax.text(5.25, 2.75, '近路直接送来 8', color=TEAL, ha='center', fontsize=13)
    ax.text(1.65, .40, '若希望保留 8：普通块要算出 8，残差块的卷积分支只需给 0。', fontsize=12, color=INK)
    save(fig, output, 'story_residual_block')


def change_example(output):
    fig, ax = plt.subplots(figsize=(8.4, 4.15))
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis('off')
    ax.text(.1, 5.56, '输入从 8 变到 9，这点变化能传多远？', color=INK, fontsize=18)
    for x, title in [(2.35, '输入变化'), (6.05, '第一块出口'), (10.15, '第二块出口')]:
        ax.text(x, 4.76, title, color=INK, fontsize=12, ha='center')

    for y, title, values in [(3.6, '普通块', ['+1', '+0.1', '+0.01']),
                             (1.1, '残差块', ['+1', '+1.1', '+1.21'])]:
        ax.text(.08, y, title, weight='bold', color=INK, fontsize=14, va='center')
        for x, value in zip([2.35, 6.05, 10.15], values):
            box(ax, x-.7, y-.34, 1.4, .68, value, INK, 16)
        for left, right in [(3.05, 5.35), (6.75, 9.45)]:
            arr(ax, left, y, right, y, SLATE)
            ax.text((left+right)/2, y-.35, '取十分之一', ha='center', va='top', fontsize=10, color=SLATE)

    for start, end, keep in [(2.35, 5.8, '+1'), (6.3, 10.15, '+1.1')]:
        ax.plot([start, start, end], [1.45, 2.12, 2.12], color=TEAL, lw=2.4)
        arr(ax, end, 2.14, end, 1.44, TEAL)
        ax.text((start+end)/2, 2.28, f'另加近路送来的 {keep}', ha='center', fontsize=11, color=TEAL)
    save(fig, output, 'story_residual_change')


def measured_errors(output):
    records = json.loads((Path(__file__).resolve().parents[1] / 'res.json').read_text())
    models = sorted(records, key=lambda model: (model['residual'], model['depth']))
    names = [f"{'ResNet' if model['residual'] else '普通网络'} {model['depth']} 层" for model in models]
    fig, axes = plt.subplots(1, 2, figsize=(8.65, 3.65), sharey=True)
    fig.subplots_adjust(left=.17, right=.975, wspace=.13, top=.81, bottom=.17)
    train = [model['train_err_clean'] for model in models]
    test = [100 - model['hist'][-1]['test'] for model in models]
    for ax, title, errors in zip(axes, ['训练集 · 5 万张原图', '测试集 · 1 万张原图'], [train, test]):
        ax.set_title(title, fontsize=14, color=INK, pad=12)
        for y, (model, error) in enumerate(zip(models, errors)):
            ax.barh(y, error, height=.45, color=TEAL if model['residual'] else SLATE)
            ax.text(error+.9, y, f'{error:.2f}%', va='center', fontsize=11, color=INK)
        ax.set(xlim=(0, 67), xticks=[0, 20, 40, 60], xlabel='认错的比例（%）')
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(models)), names, fontsize=11)
    axes[0].invert_yaxis()
    save(fig, output, 'story_residual_errors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, default=Path.cwd(), nargs='?')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    block_example(output)
    change_example(output)
    measured_errors(output)
