"""图 s1_rf(1.7):叠两层 3×3 卷积,第二层的 1 格看到原图 5×5。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
# 按感受野规则算:每层 += (k-1)×前面步长之积
rf, jump, rfs = 1, 1, []
for k, s in [(3, 1), (3, 1)]:
    rf += (k - 1) * jump; jump *= s; rfs.append(rf)
print("感受野", rfs)
fig, ax = plt.subplots(figsize=(14, 5.8))
ax.set_xlim(-0.5, 23.5); ax.set_ylim(-2.0, 8.6); ax.set_aspect('equal'); ax.axis('off')
def grid(x0, n, hi, col, lab):
    for r in range(n):
        for c in range(n):
            on = hi[0] <= r < hi[1] and hi[0] <= c < hi[1]
            ax.add_patch(Rectangle((x0 + c, n - 1 - r), 1, 1, fc=col if on else '#f9fafb', alpha=0.45 if on else 1,
                                   ec='#9ca3af', lw=1))
    ax.text(x0 + n / 2, 7.9, lab, ha='center', fontsize=12, weight='bold')
# 原图 7×7,第一层输出 7×7(填充),第二层输出 7×7;看第二层中心那格
grid(0, 7, (3 - rfs[1] // 2, 3 + rfs[1] // 2 + 1), GREEN, "原图")
grid(8, 7, (3 - rfs[0] // 2, 3 + rfs[0] // 2 + 1), BLUE, "第 1 层输出")
grid(16, 7, (3, 4), RED, "第 2 层输出")
# 虚线:红格的视野是蓝色 3×3,蓝色块的视野是绿色 5×5
for a, b in [((19, 4), (13, 5)), ((19, 3), (13, 2))]:
    ax.plot([a[0], b[0]], [a[1], b[1]], color=RED, lw=1.4, ls='--')
for a, b in [((10, 5), (6, 6)), ((10, 2), (6, 1))]:
    ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=1.4, ls='--')
ax.text(19.5, -0.8, "红色这 1 格", ha='center', fontsize=11, color=RED)
ax.text(11.5, -0.8, f"它看第 1 层的 {rfs[0]}×{rfs[0]}", ha='center', fontsize=11, color=BLUE)
ax.text(3.5, -0.8, f"合起来看原图 {rfs[1]}×{rfs[1]}", ha='center', fontsize=11, color=GREEN)
ax.text(11.25, -1.75, "第 1 层每格各看原图 3×3,蓝色 3×3 块盖住的原图范围拼起来就是绿色 5×5", ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_rf.png'))
