"""同一张照片，两种问题。例：python fig/story_clip_compare.py ./story_clip_compare.png"""
import argparse
from pathlib import Path
import re

from PIL import Image

from base import plt
from chk import chk


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path, nargs='?', default=Path('story_clip_compare.png'))
args = parser.parse_args()

fixed = (ROOT / 'fixed_class.out').read_text(encoding='utf-8')
shapes = (ROOT / 'shapes.out').read_text(encoding='utf-8')
winner, probability = re.search(r'^([a-z][a-z ]+?)\s+([\d.]+)$', fixed, re.M).groups()
sentences = re.findall(r'^余弦相似度 (.+?)\s+([\d.]+)$', shapes, re.M)
assert len(sentences) == 2 and '类别表里有没有 giraffe: False' in fixed

fig = plt.figure(figsize=(9.3, 5.2))
photo = fig.add_axes([.03, .15, .27, .70])
photo.imshow(Image.open(ROOT / 'giraffe.jpg'))
photo.axis('off')
fig.text(.16, .105, '同一张 giraffe.jpg', ha='center', fontsize=12)
fig.text(.35, .88, '从 1000 个固定类别中选哪一个？', color='#754516', weight='bold', fontsize=16)
fig.text(.35, .76, 'ResNet-18', fontsize=13)
fig.text(.35, .66, f'第一名：{winner.strip()}（岩蟒）', fontsize=14)
fig.text(.89, .66, f'{float(probability):.1%}', ha='right', fontsize=14)
fig.text(.35, .57, '概率分给 1000 个类别，长颈鹿没有位置。', fontsize=11)
fig.add_artist(plt.Line2D([.35, .94], [.51, .51], transform=fig.transFigure, color='#b2bbc4'))
fig.text(.35, .42, '这张照片更配下面哪一句？', color='#16547a', weight='bold', fontsize=16)
fig.text(.35, .32, 'CLIP', fontsize=13)
for y, (sentence, score) in zip([.23, .15], sentences):
    fig.text(.35, y, sentence, fontsize=14)
    fig.text(.89, y, score, fontsize=14, ha='right')
fig.text(.35, .06, '每句各算一个余弦，两项不需要加起来等于 1。', fontsize=11)
chk(fig)
fig.savefig(args.output, dpi=150)
plt.close(fig)
