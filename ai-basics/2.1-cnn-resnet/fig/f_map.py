"""图 s1_map(1.3):输出每一格对应原图上一个 3×3 窗口,分数高的格子沿着竖边排开。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch, torch.nn.functional as F
a = torch.tensor([[0, 0, 9, 9, 9]] * 3 + [[0, 0, 0, 9, 9]] * 2).float()
k = torch.tensor([[-1., 0, 1]] * 3)
o = F.conv2d(a[None, None], k[None, None])[0, 0].int().tolist()
A = a.int().tolist()
edge = [row.index(9) for row in A]            # 每行第一个亮格的列号 = 竖边位置
print("输出", o); print("每行竖边在列", edge)
cm = plt.get_cmap('Oranges')
def img(ax, x0, y0, s=1.0, fs=12, edge_line=True):
    for r in range(5):
        for c in range(5):
            v = A[r][c]
            ax.add_patch(Rectangle((x0 + c * s, y0 + (4 - r) * s), s, s, fc='#374151' if v == 0 else '#f3f4f6', ec='#9ca3af', lw=1))
            ax.text(x0 + (c + .5) * s, y0 + (4.5 - r) * s, str(v), ha='center', va='center', fontsize=fs,
                    color='white' if v == 0 else '#111827')
    if edge_line:
        pts = []
        for r, e in enumerate(edge): pts += [(x0 + e * s, y0 + (5 - r) * s), (x0 + e * s, y0 + (4 - r) * s)]
        ax.plot(*zip(*pts), color=PUR, lw=4.5, solid_capstyle='round', zorder=5)
def out(ax, x0, y0, s, fs=13, boxes=()):
    for r in range(3):
        for c in range(3):
            v = o[r][c]
            ax.add_patch(Rectangle((x0 + c * s, y0 + (2 - r) * s), s, s, fc=cm(0.08 + 0.75 * v / 27), ec='white', lw=2))
            ax.text(x0 + (c + .5) * s, y0 + (2.5 - r) * s, str(v), ha='center', va='center', fontsize=fs, weight='bold',
                    color='white' if v >= 18 else '#111827')
    for (r, c), col in boxes:
        ax.add_patch(Rectangle((x0 + c * s + .05 * s, y0 + (2 - r) * s + .05 * s), .9 * s, .9 * s, fc='none', ec=col, lw=3, zorder=6))
fig = plt.figure(figsize=(14, 10.2))
top = fig.add_axes([0.02, 0.45, 0.96, 0.53]); top.axis('off'); top.set_aspect('equal')
top.set_xlim(-1.2, 15); top.set_ylim(-1.2, 6.4)
img(top, 0, 0)
top.text(2.5, 5.6, "5×5 原图(紫线是竖边)", ha='center', fontsize=12, weight='bold')
for c in range(5): top.text(c + .5, -0.45, f"列{c}", ha='center', fontsize=10.5, color=GRAY)
for r in range(5): top.text(-0.2, 4.5 - r, f"行{r}", ha='right', va='center', fontsize=10.5, color=GRAY)
X0, S = 9.0, 1.5
boxes = [((0, 1), RED), ((1, 2), BLUE), ((0, 2), GREEN)]
out(top, X0, 0.25, S, boxes=boxes)
top.text(X0 + 1.5 * S, 5.6, "3×3 输出(颜色越深分数越高)", ha='center', fontsize=12, weight='bold')
for c in range(3): top.text(X0 + (c + .5) * S, -0.2, f"列{c}", ha='center', fontsize=10.5, color=GRAY)
for r in range(3): top.text(X0 - 0.15, 0.25 + (2.5 - r) * S, f"行{r}", ha='right', va='center', fontsize=10.5, color=GRAY)
# 圈出 27 的格子:(0,0)(0,1)(1,1)(2,1)
y = lambda r: 0.25 + (3 - r) * S
poly = [(X0, y(0)), (X0 + 2 * S, y(0)), (X0 + 2 * S, y(3)), (X0 + S, y(3)), (X0 + S, y(1)), (X0, y(1))]
top.add_patch(Polygon(poly, closed=True, fc='none', ec=PUR, lw=3.2, ls='--', zorder=7))
top.text(X0 + 3 * S + 0.25, y(0) - 0.2, "紫色虚线圈住的\n是 4 个 27:\n上面靠左,\n下面往右收,\n和左边竖边\n的走向一致", ha='left', va='top', fontsize=10.5, color=PUR)
arr(top, 5.6, 2.5, X0 - 0.9, 2.5)
top.text((5.6 + X0 - 0.9) / 2, 2.8, "核每行 -1, 0, 1\n滑一遍", ha='center', va='bottom', fontsize=10.5, color='#374151')
# 下排:三个窗口位置
lab = ["3 行都是左 0 右 9\n9 + 9 + 9 = 27", "只有最下一行跨过边\n0 + 0 + 9 = 9", "窗口里全是 9\n0 + 0 + 0 = 0"]
for i, (((r, c), col), t) in enumerate(zip(boxes, lab)):
    ax = fig.add_axes([0.02 + i * 0.33, 0.02, 0.3, 0.4]); ax.axis('off'); ax.set_aspect('equal')
    ax.set_xlim(-0.3, 8.6); ax.set_ylim(-2.4, 6.3)
    s = 0.95
    img(ax, 0, 0.6, s=s, fs=10.5, edge_line=False)
    ax.add_patch(Rectangle((c * s, 0.6 + (2 - r) * s), 3 * s, 3 * s, fc='none', ec=col, lw=3, zorder=6))
    ax.text(2.4, 5.65, f"窗口左上角在 ({r},{c})", ha='center', fontsize=11.5, weight='bold', color=col)
    ax.text(2.4, 0.1, f"盖住行 {r}~{r+2}、列 {c}~{c+2}", ha='center', va='top', fontsize=10.5, color='#374151')
    ax.text(2.4, -0.75, t, ha='center', va='top', fontsize=10.5, color=col)
    arr(ax, 5.0, 3.0, 6.0, 3.0, c=col)
    ax.add_patch(Rectangle((6.2, 2.35), 1.3, 1.3, fc=cm(0.08 + 0.75 * o[r][c] / 27), ec=col, lw=3))
    ax.text(6.85, 3.0, str(o[r][c]), ha='center', va='center', fontsize=13, weight='bold', color='white' if o[r][c] >= 18 else '#111827')
    ax.text(6.85, 4.0, f"输出 ({r},{c})", ha='center', fontsize=10.5, color=col)
fig.text(0.5, 0.465, "输出每一格 = 原图上一个窗口位置的分数:输出 (i,j) 来自窗口左上角放在原图 (i,j) 时", ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_map.png'))
