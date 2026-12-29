"""图 s2_params(2.5):全连接里一个输出连到全部像素 vs 卷积里同一个 3×3 核在各处重复使用。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
from matplotlib.patches import Circle
N = 8
fig, axs = plt.subplots(1, 2, figsize=(14, 6.6))
def grid(ax, x0=0, y0=0):
    for r in range(N):
        for c in range(N):
            ax.add_patch(Rectangle((x0 + c, y0 + r), 1, 1, fc='#f9fafb', ec='#d1d5db', lw=1))
# 左:全连接
ax = axs[0]; ax.set_xlim(-0.5, 13); ax.set_ylim(-2.2, 9.6); ax.set_aspect('equal'); ax.axis('off')
grid(ax)
for j, (oy, col) in enumerate(((6.0, BLUE), (2.0, ORG))):
    for r in range(N):
        for c in range(N):
            ax.plot([c + .5, 11.2], [r + .5, oy], color=col, lw=0.45, alpha=0.55, zorder=1)
    ax.add_patch(Circle((11.6, oy), 0.45, fc='white', ec=col, lw=2.2, zorder=3))
    ax.text(11.6, oy, f"{j+1}", ha='center', va='center', fontsize=11, weight='bold', zorder=4)
    ax.text(11.6, oy - 0.85, f"输出 {j+1}", ha='center', va='top', fontsize=10.5, color=col)
ax.text(6, 9.1, "全连接:一个输出连到全部像素", ha='center', fontsize=12.5, weight='bold')
ax.text(6, -0.9, f"8×8 = {N*N} 个像素 × 2 个输出 = {2*N*N} 条线", ha='center', fontsize=11)
ax.text(6, -1.7, "每条线一个权重,每个权重只用 1 次", ha='center', fontsize=11, color='#374151')
# 右:卷积
ax = axs[1]; ax.set_xlim(-0.5, 13); ax.set_ylim(-2.2, 9.6); ax.set_aspect('equal'); ax.axis('off')
grid(ax)
for (r, c) in ((0, 0), (0, 5), (3, 2), (5, 5), (5, 0)):
    ax.add_patch(Rectangle((c, N - 3 - r), 3, 3, fc=BLUE, alpha=0.18, ec=BLUE, lw=2.4))
kx, ky = 9.6, 3.0
for r in range(3):
    for c in range(3):
        ax.add_patch(Rectangle((kx + c, ky + r), 1, 1, fc=BLUE, alpha=0.35, ec=BLUE, lw=1.5))
        ax.text(kx + c + .5, ky + r + .5, f"w{(2-r)*3+c+1}", ha='center', va='center', fontsize=10.5)
ax.text(kx + 1.5, 6.5, "同一个 3×3 核\n9 个权重", ha='center', fontsize=11, color=BLUE)
ax.text(6, 9.1, "卷积:同一个核在各个位置重复用", ha='center', fontsize=12.5, weight='bold')
ax.text(6, -0.9, "蓝框是核放在不同位置(只画了 5 处,实际每个位置都放)", ha='center', fontsize=11)
ax.text(6, -1.7, "9 个权重在每个位置都算一遍:参数少,乘法多", ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's2_params.png'))
