# 对应文章:第三节 3.2 小节的图 a_reinforce(读 bandit.py 写出的 bandit_curves.pt)。另一张 a_think 是旧版文章第一节的图,新版不再用。
# 来源:写文章时的原始脚本。
# 运行:先在上一级目录 python bandit.py,再 cd fig; python a_figs.py
# 输入:../bandit_curves.pt;图写在当前目录。
import sys; sys.path.insert(0,'.')
from base import *
from chk import chk
import torch
# ---- a_think
fig,ax=plt.subplots(figsize=(10,4.2)); ax.set_xlim(0,10); ax.set_ylim(0,4.2); ax.axis('off')
ax.text(0.1,3.85,'普通模型',fontsize=12,weight='bold',color=BLUE)
box(ax,0.1,2.9,2.0,0.7,'问题',GRAY); box(ax,5.6,2.9,1.6,0.7,'答案',GREEN)
arr(ax,2.1,3.25,5.6,3.25)
ax.text(3.85,3.4,'直接生成答案',ha='center',fontsize=10.5)
ax.text(7.5,3.25,'约几十个 token,每个都要 decode 一次',va='center',fontsize=10.5)
ax.text(0.1,2.1,'推理模型',fontsize=12,weight='bold',color=RED)
box(ax,0.1,1.2,1.4,0.7,'问题',GRAY)
ax.add_patch(Rectangle((2.0,1.1),5.0,0.9,fc='#fee2e2',ec=RED,lw=2))
ax.text(4.5,1.55,'长思考(思维链):试、验算、改错',ha='center',va='center',fontsize=10.5)
box(ax,7.5,1.2,1.5,0.7,'答案',GREEN)
arr(ax,1.5,1.55,2.0,1.55); arr(ax,7.0,1.55,7.5,1.55)
ax.text(4.5,0.55,'思考部分的每个 token 也要逐个 decode:几千到几万个 token',ha='center',fontsize=10.5,color=RED)
ax.text(4.5,0.15,'decode 受内存带宽限制,慢(1.8 第一节),所以更贵、更慢',ha='center',fontsize=10.5)
print('think',chk(fig)); fig.savefig('a_think.png'); plt.close()
# ---- a_reinforce
d=torch.load('../bandit_curves.pt')
fig,axs=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
for ax,off,tt in zip(axs,(0.0,1.0),('奖励 = 0 或 1','奖励 = 1 或 2(整体加 1)')):
    for name,c,lab in (('no_baseline',RED,'无基线'),('baseline',BLUE,'有基线')):
        a=torch.tensor(d[(off,name)])[:,:81]
        m=a.mean(0).numpy(); s=a.std(0).numpy(); x=np.arange(81)
        ax.plot(x,m,color=c,lw=2.2,label=lab); ax.fill_between(x,m-s,np.minimum(m+s,1),color=c,alpha=0.2)
    ax.axhline(0.9,color=GRAY,ls='--',lw=1); ax.set_title(tt,fontsize=11.5); ax.set_xlabel('训练步数',fontsize=11); clean(ax)
    ax.legend(loc='lower right',fontsize=10.5,frameon=False)
axs[0].set_ylabel('正确答案的概率',fontsize=11)
axs[0].text(2,0.93,'0.9',fontsize=10.5,color=GRAY)
fig.tight_layout(); print('rein',chk(fig)); fig.savefig('a_reinforce.png'); plt.close()
