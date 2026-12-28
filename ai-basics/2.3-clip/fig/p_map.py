# 对应文章:2.3 开头的全篇路线图 p_map。
# 来源:写文章时的原始脚本。
# 运行:cd fig && python p_map.py。
# 输入:无,文字是手写的。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

steps = [
    ("问题", "分类器只会从固定的\n类别表里挑", "例:长颈鹿被认成岩蟒;\n认新东西要重标、重训", "开头、1.1", RED),
    ("想法", "图和句子各变成向量,\n放进同一个空间", "解决:图和文字\n能直接比像不像", "第一节", BLUE),
    ("怎么训练", "一批图和句子互相找配对:\n配对的分数调高,\n配错的调低", "解决:网上的图文对\n不用人工标类别也能学", "第二节", PUR),
    ("怎么用", "类名写成句子,\n图片和哪句最像\n就是哪类", "解决:加新类别\n只要多写一句话", "第三节", GREEN),
]
fig, ax = plt.subplots(figsize=(13.6, 4.4))
ax.set_xlim(0, 13.6); ax.set_ylim(0.1, 4.5); ax.axis('off')
W, H, gap = 2.95, 3.6, 0.5
for i, (t, body, why, sec, c) in enumerate(steps):
    x = 0.1 + i * (W + gap)
    box(ax, x, 0.8, W, H, "", c)
    ax.text(x + W / 2, 0.8 + H - 0.32, t, ha='center', va='center', fontsize=13, weight='bold', color=c)
    ax.text(x + W / 2, 0.8 + H - 1.25, body, ha='center', va='center', fontsize=11, color='#111827')
    ax.plot([x + 0.25, x + W - 0.25], [0.8 + 1.3, 0.8 + 1.3], color=c, lw=0.8, alpha=0.5)
    ax.text(x + W / 2, 0.8 + 0.7, why, ha='center', va='center', fontsize=10.5, color='#374151')
    ax.text(x + W / 2, 0.4, sec, ha='center', va='center', fontsize=11, weight='bold', color=c)
    if i < 3:
        arr(ax, x + W + 0.04, 0.8 + H / 2, x + W + gap - 0.04, 0.8 + H / 2)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
