"""图 s1_fc:4 个输入、2 个输出的全连接层,每对输入输出之间一条线、一个权重。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
from matplotlib.patches import Circle
xs = [1, 2, 0, 3]
W = [[0.5, -1, 2, 1], [1, 0, -1, 0.5]]
b = [0.5, -1]
y = [2.0, 1.5]
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 6.2); ax.axis('off')
iy = [5.0, 3.8, 2.6, 1.4]       # 输入的纵坐标
oy = [4.4, 2.0]                 # 输出的纵坐标
X0, X1 = 1.6, 7.4
cols = [BLUE, ORG]
# 每条线上标权重的位置(沿线的比例),错开避免文字挤在一起
fr = [[0.30, 0.30, 0.30, 0.30], [0.68, 0.68, 0.68, 0.68]]
for j in range(2):
    for i in range(4):
        ax.plot([X0, X1], [iy[i], oy[j]], color=cols[j], lw=1.6, zorder=1)
        t = fr[j][i]
        px, py = X0 + t * (X1 - X0), iy[i] + t * (oy[j] - iy[i])
        ax.text(px, py, f"{W[j][i]:g}", fontsize=10.5, color=cols[j],
                ha='center', va='center', zorder=3,
                bbox=dict(fc='white', ec='none', pad=0.6))
for i in range(4):
    ax.add_patch(Circle((X0, iy[i]), 0.32, fc='#f3f4f6', ec='#374151', lw=1.6, zorder=2))
    ax.text(X0, iy[i], str(xs[i]), ha='center', va='center', fontsize=12, zorder=3)
    ax.text(X0 - 0.5, iy[i], f"x{i+1}", ha='right', va='center', fontsize=11.5, color='#374151')
for j in range(2):
    ax.add_patch(Circle((X1, oy[j]), 0.38, fc='white', ec=cols[j], lw=2.2, zorder=2))
    ax.text(X1, oy[j], f"{y[j]:g}", ha='center', va='center', fontsize=12, zorder=3)
    ax.text(X1 + 0.55, oy[j] + 0.2, f"输出 {j+1}(一个神经元)", ha='left', va='center',
            fontsize=11.5, color=cols[j], weight='bold')
    ax.text(X1 + 0.55, oy[j] - 0.3, f"偏置 b{j+1} = {b[j]:g}", ha='left', va='center',
            fontsize=10.5, color='#374151')
ax.text(X0, 5.85, "4 个输入", ha='center', fontsize=12, weight='bold', color='#374151')
ax.text(X1, 5.85, "2 个输出", ha='center', fontsize=12, weight='bold', color='#374151')
ax.text(5.5, 0.45, "4 × 2 = 8 条线,每条线一个权重;再加 2 个偏置,共 10 个参数",
        ha='center', fontsize=11.5, color='#111827')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_fc.png'))
