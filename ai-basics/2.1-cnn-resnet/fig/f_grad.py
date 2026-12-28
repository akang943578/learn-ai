"""画 s3_grad:56 层网络各层梯度范数(第三节 3.2),读 ../res.json。在 fig 目录下运行。"""
from base import *
from chk import chk
import json
import os, sys
SRC = os.environ.get('RES', '../res.json')
res = json.load(open(SRC))
DEEP = str(max(r['depth'] for r in res)); SHAL = str(min(r['depth'] for r in res))
GK = 'grad_avg100' if 'grad_avg100' in res[0] else 'grad_avg30'
NSTEP = GK[8:]
R = {('res' if r['residual'] else 'plain') + f"-{r['depth']}": r for r in res}
fig, ax = plt.subplots(figsize=(10, 4.6))
LAB = {'plain-' + DEEP: f'不带近路 {DEEP} 层(plain-{DEEP})', 'res-' + DEEP: f'带近路 {DEEP} 层(ResNet-{DEEP})'}
for k, c in [('plain-' + DEEP, RED), ('res-' + DEEP, BLUE)]:
    g = R[k][GK]
    ax.semilogy(range(1, len(g) + 1), g, color=c, lw=2.2, marker='o', ms=3.5, label=LAB[k])
n = (int(DEEP) - 2) // 6
for b, t in [(2 + 2 * n, '第 2 段开始\n32 通道 16×16'), (2 + 4 * n, '第 3 段开始\n64 通道 8×8')]:
    ax.axvline(b, color=GRAY, lw=1.2, ls='--')
    ax.text(b + 0.6, 3.2, t, fontsize=10.5, color='#374151', va='center')
clean(ax); ax.grid(True, color='#e5e7eb', lw=0.7, which='both')
ax.set_xlabel(f'第几层 3×3 卷积(1 = 最靠近输入,{int(DEEP)-1} = 最靠近输出)', fontsize=11)
ax.set_ylabel('梯度范数(对数刻度)', fontsize=11)
ax.set_title(f'{DEEP} 层网络,第 1 轮前 {NSTEP} 步每层梯度范数的平均', fontsize=12.5)
ax.legend(fontsize=11, frameon=False, loc='lower left')
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
ax.yaxis.set_major_locator(FixedLocator([0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0])); ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
chk(fig); fig.savefig('s3_grad.png')
