"""图 s3_hand(3.3):两层「乘一个权重」的小网络,没近路 vs 有近路,数值用 autograd 实算。在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch
from matplotlib.patches import Circle
R = {}
for name, res in (("plain", False), ("res", True)):
    x = torch.tensor(2., requires_grad=True); w1 = torch.tensor(.1, requires_grad=True); w2 = torch.tensor(.1, requires_grad=True)
    h = x + w1 * x if res else w1 * x
    y = h + w2 * h if res else w2 * h
    gx, gw1 = torch.autograd.grad(y, (x, w1))
    R[name] = dict(h=h.item(), y=y.item(), gx=gx.item(), gw1=gw1.item())
    print(name, {k: round(v, 4) for k, v in R[name].items()})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
for ax, (name, title, col) in zip(axs, (("plain", "没近路:每层 输出 = w × 输入", RED), ("res", "有近路:每层 输出 = 输入 + w × 输入", BLUE))):
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.set_aspect('equal'); ax.axis('off')
    r = R[name]; pts = [(1.2, "x", 2.0), (5, "h", r['h']), (8.8, "y", r['y'])]
    for px, lab, v in pts:
        ax.add_patch(Circle((px, 3), 0.62, fc='white', ec=col, lw=2.2))
        ax.text(px, 3.1, lab, ha='center', va='center', fontsize=12, weight='bold')
        ax.text(px, 2.12, f"= {v:g}", ha='center', va='top', fontsize=11.5)
    for (a, _, _), (b, _, _), w in zip(pts[:-1], pts[1:], ("w1 = 0.1", "w2 = 0.1")):
        arr(ax, a + 0.65, 3, b - 0.65, 3, c=col)
        ax.text((a + b) / 2, 3.2, "× " + w, ha='center', fontsize=10.5, color=col)
        if name == "res":
            ax.annotate('', xy=(b - 0.35, 3.55), xytext=(a + 0.35, 3.55),
                        arrowprops=dict(arrowstyle='-|>', color=GREEN, lw=1.8, connectionstyle='arc3,rad=-0.45'))
            ax.text((a + b) / 2, 4.6, "近路:+ 输入", ha="center", fontsize=10.5, color=GREEN)
    ax.text(5, 5.25, title, ha='center', fontsize=12.5, weight='bold', color=col)
    ax.text(5, 0.95, f"y 对 x 的梯度 {r['gx']:.2f}", ha='center', fontsize=12, weight='bold', color=col)
    ax.text(5, 0.3, f"y 对 w1 的梯度 {r['gw1']:.2f}", ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's3_hand.png'))
