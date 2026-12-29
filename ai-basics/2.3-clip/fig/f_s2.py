# 对应文章:2.3 第二节的图 s2_matrix(训练前后 8×8 相似度)、s2_batch(N=8 和 N=64,横轴是看过的图文对数)。
# 来源:写文章时的原始脚本。
# 运行:先跑 python toy.py 32 1 生成 toy_mat_N32_noise1.pt,再 cd fig && python f_s2.py。
# 输入:../toy_mat_N32_noise1.pt、../toy_N8_noise2.out、../toy_N8_noise2_4000.out、../toy_N64_noise2.out。
from base import *
from chk import chk
import torch
d = torch.load('../toy_mat_N32_noise1.pt')
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, k, t in zip(axs, ['before', 'after'], ['首次更新前', '第 501 次更新后']):
    m = d[k].numpy()
    im = ax.imshow(m, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f'{m[i,j]:.1f}', ha='center', va='center',
                    fontsize=10.5, color='white' if abs(m[i,j]) > 0.6 else 'black')
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    ax.set_xticklabels([f'话{j+1}' for j in range(8)], fontsize=10.5)
    ax.set_yticklabels([f'图{i+1}' for i in range(8)], fontsize=10.5)
    ax.set_title(t, fontsize=13)
bar = fig.colorbar(im, ax=axs, shrink=0.8)
bar.set_label('余弦相似度', fontsize=10.5)
bar.ax.tick_params(labelsize=10.5)
chk(fig); fig.savefig('s2_matrix.png')

def read(f):
    r = [l.split() for l in open(f)]
    return [int(x[1]) for x in r], [float(x[7]) for x in r]
# 准确率在本次更新后测，所以实际更新次数 = 日志编号 + 1。
fig, ax = plt.subplots(figsize=(8.6, 4.6))
runs = [('../toy_N8_noise2.out', 8, ORG, '--', 'N=8，501 次更新'),
        ('../toy_N8_noise2_4000.out', 8, ORG, '-', 'N=8，4,001 次更新'),
        ('../toy_N64_noise2.out', 64, BLUE, '-', 'N=64，501 次更新')]
for f, n, c, ls, lab in runs:
    s_, a = read(f); x = [(k + 1) * n / 1000 for k in s_]
    ax.plot(x, a, ls, marker='o', color=c, lw=2.2, label=lab, ms=5)
ax.text(2.6, 0.885, '0.825', color=ORG, fontsize=11, va='center')
ax.text(32 + 0.6, 0.885, '0.900', color=ORG, fontsize=11, va='center')
ax.text(32 + 0.6, 0.945, '0.923', color=BLUE, fontsize=11, va='center')
ax.axhline(0.01, color=GRAY, ls='--', lw=1)
ax.text(14, 0.045, '瞎猜 = 1/100', color=GRAY, fontsize=10.5)
ax.set_xlim(-0.5, 36); ax.set_ylim(0, 1.05)
ax.tick_params(labelsize=10.5)
ax.set_xlabel('累计训练图文对数（千对）= 更新次数 × N ÷ 1,000', fontsize=11)
ax.set_ylabel('100 选 1 准确率', fontsize=11)
ax.legend(fontsize=10.5, loc='lower right', bbox_to_anchor=(1.0, 0.12), frameon=False); clean(ax)
chk(fig); fig.savefig('s2_batch.png')
