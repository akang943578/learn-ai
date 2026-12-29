"""全篇路线图 p_map:全连接的毛病 → 卷积 → 训练 CNN → 叠深变差 → 残差。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
steps = [
    ("问题", "全连接看图片\n参数多,每个位置\n各用自己的权重", "开头、1.2", RED),
    ("第一节", "卷积:3×3 小窗口\n在图上滑,\n整张图共用一组数", "1.1~1.7", BLUE),
    ("第二节", "从零写小 CNN,\n在 CIFAR-10 上训练,\n和全连接比", "2.1~2.6", PUR),
    ("新问题", "层数叠多了,\n训练集上\n反而更差", "3.1~3.2", ORG),
    ("第三节", "残差:y = x + F(x)\n加一条近路,\nResNet 能叠很深", "3.3~3.6", GREEN),
]
fig, ax = plt.subplots(figsize=(13.5, 3.8))
ax.set_xlim(0, 13.5); ax.set_ylim(0, 3.8); ax.axis('off')
W, G = 2.3, 0.45
for i, (h, t, s, c) in enumerate(steps):
    x = 0.1 + i * (W + G)
    box(ax, x, 0.3, W, 2.7, "", c)
    ax.text(x + W / 2, 2.6, h, ha='center', va='center', fontsize=12.5, weight='bold', color=c)
    ax.text(x + W / 2, 1.55, t, ha='center', va='center', fontsize=10.5, color='#111827')
    ax.text(x + W / 2, 0.6, s, ha='center', va='center', fontsize=10.5, color=GRAY)
    if i: arr(ax, x - G + 0.03, 1.65, x - 0.03, 1.65)
ax.text(6.75, 3.5, "全篇主线:同一张 CIFAR-10 的 32×32 小猫图", ha='center', fontsize=12, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
