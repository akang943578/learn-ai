"""图 s1_pool(1.6):4×4 输入做 2×2 最大池化。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch, torch.nn.functional as F
X = torch.tensor([[1, 3, 2, 0], [5, 2, 1, 1], [0, 1, 7, 2], [2, 4, 3, 6]]).float()
Y = F.max_pool2d(X[None, None], 2)[0, 0].int().tolist()
print("池化输出", Y)
C = [['#fee2e2', '#dbeafe'], ['#dcfce7', '#fef3c7']]
E = [[RED, BLUE], [GREEN, ORG]]
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.set_xlim(-0.3, 9.6); ax.set_ylim(-1.2, 5.0); ax.set_aspect('equal'); ax.axis('off')
for r in range(4):
    for c in range(4):
        br, bc = r // 2, c // 2
        blk = X[2*br:2*br+2, 2*bc:2*bc+2]
        ismax = X[r, c] == blk.max()
        ax.add_patch(Rectangle((c, 3 - r), 1, 1, fc=C[br][bc], ec='white', lw=2))
        ax.text(c + .5, 3.5 - r, f"{int(X[r, c])}", ha='center', va='center',
                fontsize=15 if ismax else 12, weight='bold' if ismax else 'normal', color='#111827')
for br in range(2):
    for bc in range(2):
        ax.add_patch(Rectangle((2*bc, 2 - 2*br), 2, 2, fc='none', ec=E[br][bc], lw=2.5))
        ax.add_patch(Rectangle((6.5 + 1.2*bc, 2.6 - 1.2*br), 1.2, 1.2, fc=C[br][bc], ec=E[br][bc], lw=2.5))
        ax.text(7.1 + 1.2*bc, 3.2 - 1.2*br, str(Y[br][bc]), ha='center', va='center', fontsize=15, weight='bold')
arr(ax, 4.3, 2.3, 6.2, 2.3)
ax.text(5.25, 2.6, "每块留最大", ha='center', fontsize=11, color='#374151')
ax.text(2, 4.4, "4×4 输入,切成 4 个 2×2 块", ha='center', fontsize=12, weight='bold')
ax.text(7.7, 4.4, "2×2 输出", ha='center', fontsize=12, weight='bold')
ax.text(4.6, -0.7, "加粗的数是每块里最大的那个;池化没有参数,只挑数", ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_pool.png'))
