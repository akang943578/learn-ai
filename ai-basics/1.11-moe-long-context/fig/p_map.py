# 对应文章:开头的全篇路线图 p_map。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python p_map.py
# 输入:无。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

moe = [
    ("想让模型更聪明", "1.7:参数越多,损失越低", "第一节", GRAY),
    ("稠密模型太贵", "每个 token 都用全部参数,\n参数翻倍,计算就翻倍", "第一节", BLUE),
    ("拆成很多专家", "每个 token 只用其中 2 个,\n用存储换聪明", "第一节", BLUE),
    ("路由器怎么学会分工", "手算一个 token 的全过程,\n防止都挤到一个专家", "第二节", BLUE),
    ("实测:为什么反而变慢", "小模型上 MoE 更慢,\n规模够大才划算", "第三节", ORG),
]
ctx = [
    ("想一次读更长的文字", "一本书、一份 10 万字合同", "第四节", GRAY),
    ("三个难点", "注意力计算 ∝ 长度²\nKV 缓存随长度变大\n没见过的位置", "第四节", RED),
    ("三类办法", "改位置编码(RoPE、插值)\n只看附近(滑动窗口)\n省显存的算法", "第五节", GREEN),
]
H = 1.0; gap = 0.55
n = len(moe)
fig, ax = plt.subplots(figsize=(12.6, 8.4))
ax.set_xlim(0, 12.6); ax.set_ylim(-0.2, n * (H + gap) + 0.55); ax.axis('off')
top = n * (H + gap) + 0.2
ax.text(3.1, top, "MoE 这条线", ha='center', va='center', fontsize=13.5, weight='bold', color=BLUE)
ax.text(9.6, top, "长上下文这条线", ha='center', va='center', fontsize=13.5, weight='bold', color=GREEN)

def column(steps, x0, n_rows):
    ys = []
    for i, (t, note, sec, c) in enumerate(steps):
        y = (n_rows - 1 - i) * (H + gap) + 0.2
        ys.append(y)
        box(ax, x0, y, 2.5, H, t, c, fs=11.5)
        ax.text(x0 + 2.65, y + H * 0.58, note, ha='left', va='center', fontsize=10.5, color='#374151')
        ax.text(x0 + 2.65, y + H * 0.02, sec, ha='left', va='bottom', fontsize=10.5,
                color=c if c != GRAY else '#4b5563', weight='bold')
        if i:
            arr(ax, x0 + 1.25, ys[i - 1], x0 + 1.25, y + H)
    return ys

column(moe, 0.2, n)
column(ctx, 6.9, n)
ax.plot([6.6, 6.6], [0.1, top + 0.2], color='#e5e7eb', lw=1.5)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
