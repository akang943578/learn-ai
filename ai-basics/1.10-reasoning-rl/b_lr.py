# 对应文章:第三节 3.4 小节「三种优势写法,公平比较」。
# 来源:写文章时的原始脚本;加了 wide 参数(python b_lr.py wide 用文章里扩大后的学习率网格)。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python b_lr.py(或 python b_lr.py wide)
# 输入:无,只用 numpy、matplotlib;约 1 分钟;会写出 b_lr.pkl 和 fig/b_lr.png。
import numpy as np, sys
K, MAXS, SEEDS, TARGET = 10, 800, 100, 0.9
LRS = [0.05, 0.1, 0.2, 0.4, 0.8]
if 'wide' in sys.argv: LRS = [0.2, 0.8, 3.2, 12.8, 51.2]   # 文章里扩大网格的那次
METHODS = ['none', 'mean', 'std']

def adv_of(method, r):           # r: (S, G)
    if method == 'none': return r
    m = r.mean(1, keepdims=True)
    if method == 'mean': return r - m
    s = r.std(1, keepdims=True)
    return np.where(s > 0, (r - m) / np.where(s > 0, s, 1), 0.0)

def grad(method, th, G, rng):    # th: (S, K) -> (S, K)
    S = th.shape[0]
    p = np.exp(th - th.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    u = rng.random((S, G, 1))
    a = np.minimum((u > np.cumsum(p, 1)[:, None, :]).sum(2), K - 1)   # (S,G)
    r = (a == 0).astype(float)
    A = adv_of(method, r)
    oh = np.eye(K)[a]                                                  # (S,G,K)
    return (A[:, :, None] * (oh - p[:, None, :])).mean(1), p

def steps_to_target(method, G, lr, seed=0):
    rng = np.random.default_rng(seed)
    th = np.zeros((SEEDS, K)); hit = np.full(SEEDS, MAXS, float); done = np.zeros(SEEDS, bool)
    for t in range(MAXS):
        g, p = grad(method, th, G, rng)
        new = (p[:, 0] >= TARGET) & ~done
        hit[new] = t; done |= new
        th += lr * g
    return hit.mean(), done.mean()

print('== 1 学习率网格: 达到 0.9 的平均步数(%d 种子, 最多 %d 步)' % (SEEDS, MAXS))
best = {}
for G in [2, 4, 8]:
    for m in METHODS:
        row = []
        for lr in LRS:
            h, d = steps_to_target(m, G, lr)
            row.append((h, d, lr))
        ok = [x for x in row if x[1] == 1.0]
        b = min(ok) if ok else min(row)
        best[(m, G)] = b
        print('G=%d %-4s ' % (G, m) + ' '.join('%.2f:%.0f%s' % (lr, h, '' if d == 1 else '*') for h, d, lr in row)
              + '  best lr=%.2f steps=%.0f' % (b[2], b[0]))

print('== 2 梯度方差(固定 logits, 采样 1000 次, 方差迹 / 平均梯度长度^2)')
varres = {}
for p0 in [0.1, 0.5]:
    th = np.log(np.array([p0] + [(1 - p0) / (K - 1)] * (K - 1)))
    for G in [2, 4, 8]:
        for m in METHODS:
            rng = np.random.default_rng(1)
            g, _ = grad(m, np.tile(th, (1000, 1)), G, rng)
            mu = g.mean(0); tr = ((g - mu) ** 2).sum(1).mean()
            varres[(p0, G, m)] = (tr / (mu ** 2).sum(), np.linalg.norm(mu), tr)
            print('p0=%.1f G=%d %-4s |mean grad|=%.4f var_trace=%.4f norm_var=%.2f' % ((p0, G, m) + (np.linalg.norm(mu), tr, tr / (mu ** 2).sum())))

print('== 3 有效步长对齐: 每种做法的学习率乘 |无基线平均梯度| / |自己的平均梯度| (起始状态 p0=0.1), 基准 lr=0.1')
matched = {}
th0 = np.log(np.array([0.1] + [0.1] * (K - 1)))
for G in [2, 4, 8]:
    norms = {}
    for m in METHODS:
        g, _ = grad(m, np.tile(th0, (20000, 1)), G, np.random.default_rng(5)); norms[m] = np.linalg.norm(g.mean(0))
    for m in METHODS:
        sc = norms['none'] / norms[m]
        h, d = steps_to_target(m, G, 0.1 * sc)
        matched[(m, G)] = (h, sc)
        print('G=%d %-4s scale=%.2f lr=%.3f steps=%.0f reached=%.2f' % (G, m, sc, 0.1 * sc, h, d))
import pickle; pickle.dump((best, varres, matched), open('b_lr.pkl', 'wb'))
sys.path.insert(0, 'fig')
from base import *
from chk import chk
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
names = {'none': '无基线', 'mean': '组均值基线', 'std': 'GRPO 式'}
cols = {'none': GRAY, 'mean': BLUE, 'std': RED}
Gs = [2, 4, 8]; w = 0.26
for i, m in enumerate(METHODS):
    axs[0].bar(np.arange(3) + (i - 1) * w, [matched[(m, G)][0] for G in Gs], w, color=cols[m], label=names[m])
    axs[1].bar(np.arange(3) + (i - 1) * w, [varres[(0.1, G, m)][0] for G in Gs], w, color=cols[m], label=names[m])
for ax, t, yl in zip(axs, ['每步前进距离对齐后, 达到 0.9 的步数', '同一状态(答对概率 0.1)的梯度噪声'], ['平均步数', '方差 / 平均梯度长度²']):
    ax.set_xticks(range(3)); ax.set_xticklabels(['G=2', 'G=4', 'G=8'], fontsize=11)
    ax.set_title(t, fontsize=12); ax.set_ylabel(yl, fontsize=11); clean(ax)
axs[0].set_ylim(0, 340); axs[0].legend(fontsize=10.5, frameon=False, ncol=3, loc='upper center')
plt.tight_layout(); chk(fig); plt.savefig('fig/b_lr.png')
