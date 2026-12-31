"""重画猫图的候选份额；在章节目录运行 python fig/story_clip_use.py。"""

import argparse
import re
from pathlib import Path

from base import plt
from chk import chk


def draw(output):
    log = Path(__file__).resolve().parents[1] / 'clip_zeroshot.out'
    entries = re.findall(r'^  (\w+) +余弦 ([\d.]+) +概率 ([\d.]+)',
                         log.read_text(encoding='utf-8'), re.MULTILINE)
    scores = {label: (float(cos), float(share)) for label, cos, share in entries}
    cat_cos, cat = scores['cat']
    dog_cos, dog = scores['dog']
    total = cat + dog
    colors = ['#14665f', '#874710', '#536477']
    rows = [[cat, dog, 1 - total], [cat / total, dog / total]]
    names = ['猫', '狗', '其余八项']

    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    fig.subplots_adjust(left=.14, right=.97, top=.74, bottom=.17)
    ax.set_title('同一张猫图，哪些候选一起分这 100%？', loc='left',
                 fontsize=17, weight='bold', pad=17)
    for y, shares in zip([1, 0], rows):
        left = 0
        for name, color, share in zip(names, colors, shares):
            ax.barh(y, share, left=left, height=.61, color=color, edgecolor='white')
            ax.text(left + share / 2, y, f'{name}  {share:.1%}', ha='center',
                    va='center', color='white', fontsize=12, weight='bold')
            left += share
    ax.set_yticks([1, 0], ['十个候选', '只留猫狗'], fontsize=12)
    ax.set(xticks=[], xlim=(0, 1), ylim=(-.6, 1.6))
    ax.tick_params(axis='both', length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0, -.12, f'两轮余弦相同：猫 {cat_cos:.4f}，狗 {dog_cos:.4f}。',
            transform=ax.transAxes, fontsize=12)
    chk(fig)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path,
                        default=Path(__file__).with_name('story_clip_use.png'))
    draw(parser.parse_args().output)
