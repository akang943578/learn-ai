"""图 s1_slide(1.3):3×3 窗口在 5×5 图上滑到 3 个位置,每处打一个分。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch, torch.nn.functional as F
a = torch.tensor([[0, 0, 9, 9, 9]] * 3 + [[0, 0, 0, 9, 9]] * 2).float()
k = torch.tensor([[-1., 0, 1]] * 3)
o = F.conv2d(a[None, None], k[None, None])[0, 0].int().tolist()
pos = [(0, 0), (1, 2), (2, 0)]
cols = [RED, BLUE, GREEN]
fig, ax = plt.subplots(figsize=(15, 5.6))
ax.set_xlim(-0.2, 30.8); ax.set_ylim(-1.6, 8.4); ax.axis('off'); ax.set_aspect('equal')
def grid(x0, y0, M, s=1.0, hi=None, fs=11):
    n, m = len(M), len(M[0])
    for r in range(n):
        for c in range(m):
            v = M[r][c]
            fc = hi.get((r, c), 'white') if hi is not None else ('#374151' if v == 0 else '#f3f4f6')
            ax.add_patch(Rectangle((x0 + c * s, y0 - (r + 1) * s), s, s, fc=fc, ec='#9ca3af', lw=1))
            tc = 'white' if (hi is None and v == 0) else '#111827'
            ax.text(x0 + (c + .5) * s, y0 - (r + .5) * s, f"{v:g}", ha='center', va='center', fontsize=fs, color=tc)
# 核
ax.text(1.5, 7.6, "3×3 核", ha='center', fontsize=12, weight='bold')
grid(0, 7, k.int().tolist(), hi={})
ax.text(1.5, 3.4, "每行 -1, 0, 1\n右列减左列", ha='center', va='top', fontsize=10.5, color='#374151')
A = a.int().tolist()
for i, ((r, c), col) in enumerate(zip(pos, cols)):
    x0 = 4.6 + i * 8.6
    scan_number = r * len(o[0]) + c + 1
    ax.text(x0 + 2.5, 7.6, f"第 {scan_number} 个窗口：({r},{c})", ha='center', fontsize=12, weight='bold', color=col)
    grid(x0, 7, A)
    ax.add_patch(Rectangle((x0 + c, 7 - r - 3), 3, 3, fc='none', ec=col, lw=3.2))
    # 输出
    ox = x0 + 5.6
    hi = {(rr, cc): '#fde68a' if (rr, cc) == (r, c) else 'white' for rr in range(3) for cc in range(3)}
    grid(ox, 6.0, o, s=0.9, hi=hi, fs=10.5)
    ax.add_patch(Rectangle((ox + c * .9, 6.0 - (r + 1) * .9), .9, .9, fc='none', ec=col, lw=3))
    ax.text(ox + 1.35, 6.4, "输出 3×3", ha='center', fontsize=10.5, color='#374151')
    win = a[r:r+3, c:c+3]
    terms = [int(win[j, 2] - win[j, 0]) for j in range(3)]
    ax.text(x0 + 2.5, 1.2, "每行 右-左: " + ", ".join(map(str, terms)), ha='center', fontsize=11, color='#111827')
    ax.text(x0 + 2.5, 0.2, f"相加 = {o[r][c]}", ha='center', fontsize=12, weight='bold', color=col)
ax.text(15, -1.2, "按从左到右、从上到下的顺序扫描，这里抽出 3 个窗口。坐标是窗口左上角的（行，列），从 0 数起。深色是 0，浅色是 9。",
        ha='center', fontsize=11, color='#374151')
print("输出", o)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_slide.png'))
