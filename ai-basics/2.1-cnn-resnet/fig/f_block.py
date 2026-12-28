"""画 s3_block:残差块结构(第三节 3.4)。在 fig 目录下运行。"""
from base import *
from chk import chk
fig, axs = plt.subplots(1, 3, figsize=(13, 6.2))
titles = ['普通块(plain)', '残差块:近路直接加', '残差块:形状变了,近路用 1×1 卷积']
for k, ax in enumerate(axs):
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, 11); ax.axis('off')
    ax.set_title(titles[k], fontsize=13)
    first = '3×3 卷积\n32 通道,步长 2' if k == 2 else '3×3 卷积\n16 通道'
    second = '3×3 卷积\n32 通道' if k == 2 else '3×3 卷积\n16 通道'
    xin = 'x:16×32×32'
    yout = '输出:32×16×16' if k == 2 else '输出:16×32×32'
    ax.text(4, 10.4, xin, ha='center', fontsize=11.5)
    arr(ax, 4, 10.0, 4, 9.2)
    box(ax, 2.3, 7.8, 3.4, 1.4, first, BLUE, fs=11)
    arr(ax, 4, 7.8, 4, 7.2)
    box(ax, 2.3, 6.2, 3.4, 1.0, 'BN + ReLU', GRAY, fs=11)
    arr(ax, 4, 6.2, 4, 5.6)
    box(ax, 2.3, 4.2, 3.4, 1.4, second, BLUE, fs=11)
    arr(ax, 4, 4.2, 4, 3.6)
    box(ax, 2.3, 2.6, 3.4, 1.0, 'BN', GRAY, fs=11)
    if k == 0:
        arr(ax, 4, 2.6, 4, 0.75)
    else:
        arr(ax, 4, 2.6, 4, 2.05)
        ax.add_patch(plt.Circle((4, 1.75), 0.3, ec=RED, fc='white', lw=2))
        ax.text(4, 1.75, '+', ha='center', va='center', fontsize=15, color=RED)
        # 近路
        if k == 1: ax.plot([4, 8.2, 8.2], [9.75, 9.75, 1.75], color=RED, lw=2.2)
        else:
            ax.plot([4, 8.2, 8.2], [9.75, 9.75, 6.6], color=RED, lw=2.2)
            ax.plot([8.2, 8.2], [5.0, 1.75], color=RED, lw=2.2)
        arr(ax, 8.2, 1.75, 4.32, 1.75, RED)
        if k == 1:
            ax.text(8.45, 5.8, '近路\n原样抄过来\n0 个参数', fontsize=11, color=RED, va='center')
        else:
            box(ax, 7.0, 5.0, 2.4, 1.6, '1×1 卷积\n步长 2', RED, fs=11)
            ax.text(8.2, 4.2, '32×16×16', fontsize=10.5, color=RED, ha='center', va='center', bbox=dict(fc='white', ec='none', pad=1))
            ax.text(8.2, 7.6, '512 个权重', fontsize=10.5, color=RED, ha='center', va='center', bbox=dict(fc='white', ec='none', pad=1))
        ax.text(1.4, 3.1, 'F(x)', fontsize=11.5, color=BLUE, ha='center')
    if k: arr(ax, 4, 1.45, 4, 0.75)
    ax.text(4, 0.35, 'ReLU', ha='center', fontsize=11)
    ax.text(4, -0.4, yout, ha='center', fontsize=11.5)
chk(fig)
fig.savefig('s3_block.png')
