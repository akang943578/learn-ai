"""画 3.2 的实测预测图：python fig/story_vit_predictions.py [输出 PNG]。

照片来源及授权见文章 3.2；猫图的裁切版本沿用 CC BY-SA 3.0。
"""
import argparse
import re
from pathlib import Path

from PIL import Image

from base import plt
from chk import chk


ROOT = Path(__file__).resolve().parents[1]
# 用英文日志标签的首个名称查中文名；日志里的别名可能被截断。
LABELS = {
    'tabby': '虎斑猫', 'tiger cat': '虎纹猫', 'Egyptian cat': '埃及猫',
    'golden retriever': '金毛寻回犬', 'Labrador retriever': '拉布拉多寻回犬',
    'kuvasz': '库瓦兹犬', 'tricycle': '三轮车',
    'bicycle-built-for-two': '双人自行车', 'moped': '轻便摩托车',
}


def predictions():
    rows = {}
    for line in (ROOT / 'vit_infer.out').read_text().splitlines():
        header = re.match(r'^\[(cat|dog|bike)\]', line)
        if header:
            key = header[1]
            rows[key] = []
        result = re.match(r'^  (0\.\d+)  ([^,]+)', line)
        if result:
            rows[key].append((LABELS[result[2]], float(result[1])))
    return rows


def photo(key):
    # 与 vit_infer.py 的 square 完全相同的裁切、缩放。
    with Image.open(ROOT / 'img' / f'{key}.jpg') as source:
        image = source.convert('RGB')
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize(
        (224, 224), Image.Resampling.BICUBIC)


def draw(path):
    rows = predictions()
    fig = plt.figure(figsize=(9.6, 6.9), facecolor='white')
    fig.text(.05, .935, '看完这三张照片，你会给它们起什么名字？',
             size=21, weight='bold', color='#16354a')
    fig.text(.05, .882, '每张照片下方是同一个 ViT 的前三名。浅灰线代表 100%，蓝线表示该类的占比。',
             size=12, color='#3e5563')
    for column, key in enumerate(('cat', 'dog', 'bike')):
        x = .05 + .31 * column
        panel = fig.add_axes([x, .465, .28, .39])
        panel.imshow(photo(key))
        panel.axis('off')
        for rank, (label, value) in enumerate(rows[key], start=1):
            y = .402 - (rank - 1) * .132
            color = '#185b89' if rank == 1 else '#426782'
            fig.text(x, y, f'{rank}　{label}', size=14, color=color)
            fig.text(x + .28, y, f'{value:.3f}', ha='right', size=14,
                     color=color, weight='bold' if rank == 1 else 'normal')
            bar = fig.add_axes([x, y - .03, .28, .012])
            bar.barh(.5, 1, color='#e6edf1', height=1)
            bar.barh(.5, value, color=color, height=1)
            bar.set(xlim=(0, 1), ylim=(0, 1))
            bar.axis('off')
    fig.text(.05, .025, '猫：Von.grzanka（CC BY-SA 3.0）　狗：Janneke Vreugdenhil、Anka Friedrich（公有领域）　车：齐健（CC BY 2.0）',
             size=9, color='#445b68')
    chk(fig)
    fig.savefig(path, dpi=150, bbox_inches='tight', pad_inches=.17)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', default='story_vit_predictions.png')
    draw(parser.parse_args().output)
