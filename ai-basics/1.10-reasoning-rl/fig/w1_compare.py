# 对应文章:第一节 1.1 小节的图 w1_compare(手写示意,不读数据)。
# 运行:cd fig; python w1_compare.py
import sys; sys.path.insert(0, '.')
from base import *
from chk import chk

fig, ax = plt.subplots(figsize=(10, 6.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.6); ax.axis('off')

ax.text(5, 6.35, '题目:书架有 3 层,每层 24 本书,借走 17 本,还剩几本?(正确答案 55)',
        ha='center', fontsize=12.5, color='#111827')

# 左:普通模型
ax.text(2.3, 5.75, '普通模型:直接答', ha='center', fontsize=13, color=GRAY, weight='bold')
box(ax, 0.3, 4.3, 4.0, 1.0, '答案:65', RED, fs=13)
ax.text(2.3, 3.75, '输出约 5 个 token', ha='center', fontsize=11, color='#374151')
ax.text(2.3, 3.3, '错在哪一步看不出来', ha='center', fontsize=11, color=RED)

# 右:推理模型
ax.text(7.3, 5.75, '推理模型:先想再答', ha='center', fontsize=13, color=BLUE, weight='bold')
steps = [
    ('思考 ① 先算总数:3 × 24 = 62', '#fee2e2', RED),
    ('思考 ② 等等,核对一下:24 × 3 = 60 + 12 = 72', '#fef3c7', ORG),
    ('       刚才算错了,总数是 72', '#fef3c7', ORG),
    ('思考 ③ 再减借走的:72 − 17 = 55', '#dcfce7', GREEN),
]
y = 4.75
for t, fc, c in steps:
    ax.add_patch(FancyBboxPatch((5.1, y), 4.5, 0.48, boxstyle='round,pad=0.02,rounding_size=0.08',
                                ec=c, fc=fc, lw=1.2))
    ax.text(5.25, y + 0.24, t, va='center', fontsize=11, color='#111827')
    y -= 0.62
box(ax, 5.1, 1.55, 4.5, 0.75, '答案:55', GREEN, fs=13)
ax.text(7.35, 1.05, '输出约 60 个 token,中途发现错误并改正', ha='center', fontsize=11, color='#374151')

ax.plot([4.7, 4.7], [0.8, 5.95], color='#e5e7eb', lw=1.5)
ax.text(5, 0.3, '手写示意:两边的回答都是我编的,用来说明形式,不是某个模型的真实输出',
        ha='center', fontsize=10.5, color=GRAY)
chk(fig)
fig.savefig('w1_compare.png')
