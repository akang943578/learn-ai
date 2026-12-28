# 对应文章:第三节的图 w3_game(3.1)和 w3_grpo(3.5)。
# 运行:先在上一级目录 python game.py,再 cd fig; python w3_figs.py ../game_curves.npy
import sys
from base import *
from chk import chk
import numpy as np

# 图 1:猜答案小游戏,B 的概率随轮次
c = np.load(sys.argv[1])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
x = np.arange(c.shape[1])
for s in range(5):
    ax.plot(x, c[s], color=GRAY, lw=1, alpha=0.8)
ax.plot(x, c.mean(0), color=BLUE, lw=2.6)
ax.axhline(1/3, color=GRAY, ls='--', lw=0.8)
ax.text(24, 0.36, '起点 1/3', color='#6b7280', fontsize=10.5)
ax.text(13, 0.86, '20 次重玩的平均', color=BLUE, fontsize=11)
ax.text(5.6, 0.45, '灰线:其中 5 次', color='#6b7280', fontsize=10.5)
ax.set_xlabel('轮次(每轮抽 1 个答案)', fontsize=11)
ax.set_ylabel('正确答案 B 的概率', fontsize=11)
ax.set_ylim(0.1, 1.05); clean(ax)
ax.tick_params(labelsize=10.5)
chk(fig); fig.savefig('w3_game.png'); plt.close(fig)

# 图 2:GRPO 一组 4 份回答的优势
cases = [('一半对:奖励 1,0,0,1', [1, -1, -1, 1]),
         ('全对:奖励 1,1,1,1', [0, 0, 0, 0]),
         ('只对一个:奖励 0,0,0,1', [-0.577, -0.577, -0.577, 1.732])]
rew = [[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 1]]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (t, a), r in zip(axs, cases, rew):
    cols = [GREEN if v > 0 else (RED if v < 0 else GRAY) for v in a]
    ax.bar(range(4), a, color=cols, width=0.6)
    ax.axhline(0, color='#374151', lw=0.8)
    for i, v in enumerate(a):
        y = v + 0.12 if v >= 0 else v - 0.12
        ax.text(i, y, f'{v:+.4g}' if v else '0', ha='center',
                va='bottom' if v >= 0 else 'top', fontsize=10.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f'回答{i+1}\n{"对" if r[i] else "错"}'
                        for i in range(4)], fontsize=10.5)
    ax.set_title(t, fontsize=11)
    ax.set_ylim(-1.5, 2.3); clean(ax)
    ax.tick_params(labelsize=10.5)
axs[1].text(1.5, 0.6, '全部为 0\n这题学不到东西', ha='center',
            fontsize=10.5, color='#6b7280')
axs[0].set_ylabel('优势(正:调高,负:调低)', fontsize=11)
chk(fig); fig.savefig('w3_grpo.png'); plt.close(fig)
