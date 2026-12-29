# 对应文章:开头「全篇路线图」的图 p_map。
# 来源:写文章时的原始画图脚本。
# 运行:python fig/p_map.py(需要 matplotlib 和 Noto Sans CJK 字体)。
# 输入:无;输出 fig/p_map.png。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

fig, ax = plt.subplots(figsize=(12.6, 6.2))
ax.set_xlim(0, 12.6); ax.set_ylim(0, 6.2); ax.axis('off')
Y, H = 3.0, 1.6
items = [
    (0.1, 2.0, "图片\n合影照片", GRAY),
    (2.6, 2.3, "视觉编码器\n(眼睛)\n2.2 ViT / 2.3 CLIP", BLUE),
    (5.4, 2.0, "投影层\n(翻译)\n小 MLP", ORG),
    (9.7, 2.8, "LLM\n读图像 token\n+ 文字 token", PUR),
]
for x, w, t, c in items:
    box(ax, x, Y, w, H, t, c, fs=11.5)
box(ax, 7.75, Y + H + 0.45, 1.7, 0.9, "问题文字\n→ token", GREEN, fs=10.5)
arr(ax, 2.15, Y + H/2, 2.55, Y + H/2)
arr(ax, 4.95, Y + H/2, 5.35, Y + H/2)
arr(ax, 7.45, Y + H/2, 9.65, Y + H/2)
ax.text(8.55, Y + H/2 - 0.35, "一串图像 token", ha='center', fontsize=10.5, color='#374151')
arr(ax, 9.45, Y + H + 0.9, 10.2, Y + H + 0.05)
box(ax, 9.7, 0.6, 2.8, 1.1, "用文字回答问题", GRAY, fs=10.5)
arr(ax, 11.1, Y - 0.05, 11.1, 1.75)
# 节标注
ax.plot([2.6, 12.5], [2.35, 2.35], color='#e5e7eb', lw=0)
secs = [(4.25, 6.0, "第一节:图怎么变成 LLM 能读的 token", BLUE),
        (4.25, 2.25, "第二节:两阶段训练,先训翻译,再一起训", ORG),
        (4.25, 1.45, "第三节:跑真实模型 Qwen2-VL-2B", PUR),
         (4.25, 0.65, "看它答得怎样、哪里出错、要多少内存", PUR)]
for x, y, t, c in secs:
    ax.text(x, y, t, ha='center', va='center', fontsize=11.5, color=c, weight='bold')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
