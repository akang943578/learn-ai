"""图 s1_pad(1.6):5×5 图补一圈 0 后,3×3 窗口在步长 1 和步长 2 下能放在哪些位置。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
N, P, K = 5, 1, 3
def out(n, p, k, s): return (n + 2 * p - k) // s + 1
cases = [("不填充,步长 1", 0, 1), ("填充 1,步长 1", 1, 1), ("填充 1,步长 2", 1, 2)]
fig, axs = plt.subplots(1, 3, figsize=(15, 6.2))
for ax, (t, p, s) in zip(axs, cases):
    ax.set_xlim(-1.3, 6.3); ax.set_ylim(-3.1, 7.0); ax.set_aspect('equal'); ax.axis('off')
    M = N + 2 * p
    off = -p
    for r in range(M):
        for c in range(M):
            pad = (r < p or c < p or r >= N + p or c >= N + p)
            x, y = c + off, N - 1 - (r + off)
            ax.add_patch(Rectangle((x, y), 1, 1, fc='#f9fafb' if pad else '#dbeafe',
                                   ec=GRAY if pad else '#60a5fa', lw=1, ls='--' if pad else '-'))
            if pad: ax.text(x + .5, y + .5, "0", ha='center', va='center', fontsize=10.5, color=GRAY)
    o = out(N, p, K, s)
    starts = [i * s for i in range(o)]
    for r in starts:
        for c in starts:
            x, y = c + 1 + off, N - 1 - (r + 1 + off)   # 窗口中心
            ax.plot(x + .5, y + .5, 'o', color=RED, ms=9, zorder=5)
    r0 = 0; x, y = off, N - 1 - off
    ax.add_patch(Rectangle((x, y - 2), 3, 3, fc='none', ec=RED, lw=2.6, zorder=6))
    ax.text(2.5, 6.45, t, ha='center', fontsize=12.5, weight='bold')
    ax.text(2.5, -1.8, f"({N} + 2×{p} - {K}) ÷ {s} 向下取整 + 1 = {o}", ha='center', fontsize=11)
    ax.text(2.5, -2.7, f"红点 {o}×{o} 个 → 输出 {o}×{o}", ha='center', fontsize=11, color=RED)
    print(t, o)
fig.text(0.5, 0.04, "蓝格是 5×5 原图,虚线灰格是补的 0;红点是 3×3 窗口中心能落的位置(一个红点出一个输出数),红框是第一个窗口",
         ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_pad.png'))
