"""画 s3_plain(python f_curves.py plain)和 s3_resnet(python f_curves.py res),读 ../res.json。"""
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
C = {SHAL: BLUE, DEEP: RED}

def panel(axs, keys, title):
    for k in keys:
        r = R[k]; d = k.split('-')[1]
        ep = [h['ep'] for h in r['hist']]
        axs[0].plot(ep, [h['err'] for h in r['hist']], color=C[d], lw=2.2, marker='o', ms=4, label=k)
        axs[1].plot(ep, [100 - h['test'] for h in r['hist']], color=C[d], lw=2.2, marker='o', ms=4, label=k)
    axs[0].set_title(title + ':训练误差(每轮边训边算)', fontsize=12.5)
    axs[1].set_title(title + ':测试误差', fontsize=12.5)
    for a in axs:
        clean(a); a.set_xlabel('轮(epoch)', fontsize=11); a.set_ylabel('错误率 %', fontsize=11)
        a.legend(fontsize=11, frameon=False); a.grid(True, color='#e5e7eb', lw=0.7)

import sys
which = sys.argv[1]
if which == 'plain':
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    panel(axs, ['plain-' + SHAL, 'plain-' + DEEP], 'plain')
    chk(fig); fig.savefig('s3_plain.png')
else:
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    panel(axs[0], ['plain-' + SHAL, 'plain-' + DEEP], 'plain')
    panel(axs[1], ['res-' + SHAL, 'res-' + DEEP], 'ResNet')
    ymax = max(a.get_ylim()[1] for a in axs.flat)
    for a in axs.flat: a.set_ylim(0, ymax)
    fig.tight_layout(); chk(fig); fig.savefig('s3_resnet.png')
