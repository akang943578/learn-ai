# 对应文章:2.4 小节的图 b_route(每个专家收到的名额占比)、3.1 小节的图 b_curve(三组验证损失曲线)。
# 来源:写文章时的原始脚本;b_curve 部分换成 3.1 用的版本(加了 2400 步的竖线和说明)。
# 运行:先在上一级目录跑出 moe_res_cuda.json,再 cd fig; python b_plot.py
# 输入:../moe_res_cuda.json。
from base import *
from chk import chk
import json
r=json.load(open('../moe_res_cuda.json'))
# b_route: 两组热图
fig,axs=plt.subplots(1,2,figsize=(11,3.9))
for ax,k,t in zip(axs,('moe','moe_aux'),('不加均衡损失','加均衡损失(系数 0.01)')):
    c=np.array(r[k]['cnt']);p=c/c.sum(1,keepdims=True)
    im=ax.imshow(p,cmap='Blues',vmin=0,vmax=0.4,aspect='auto')
    for i in range(4):
        for j in range(8):
            ax.text(j,i,f'{p[i,j]*100:.0f}',ha='center',va='center',fontsize=11,color='white' if p[i,j]>0.25 else '#111827')
    ax.set_xticks(range(8));ax.set_xticklabels([f'专家{j}' for j in range(8)],fontsize=10.5)
    ax.set_yticks(range(4));ax.set_yticklabels([f'第{i}层' for i in range(4)],fontsize=10.5)
    ax.set_title(t,fontsize=12)
fig.suptitle('验证集上每个专家收到的名额占比(%),平均分配是 12.5',fontsize=12,y=1.02)
fig.tight_layout();fig.savefig('b_route.png');chk(fig)
# b_curve(3.1 的版本:加了 2400 步的竖线和说明)
fig, ax = plt.subplots(figsize=(7, 4))
for k, l, c in (('dense', '稠密', GRAY), ('moe', 'MoE 无均衡损失', RED), ('moe_aux', 'MoE 加均衡损失', BLUE)):
    cv = r[k]['curve']; ax.plot([s for s, _ in cv], [v for _, v in cv], '-o', color=c, label=l, ms=4)
ax.axvline(2400, color=GRAY, lw=1, ls='--')
ax.text(2450, 1.68, '第 2400 步后\nMoE 回升(过拟合)', fontsize=10.5, color='#111827')
ax.set_ylim(1.5, 2.1); ax.set_xlabel('训练步数', fontsize=11); ax.set_ylabel('验证损失(越低越好)', fontsize=11)
ax.legend(fontsize=11, loc='upper right'); clean(ax)
fig.savefig('b_curve.png'); chk(fig)
