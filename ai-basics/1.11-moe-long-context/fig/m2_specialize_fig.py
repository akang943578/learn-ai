# 对应文章:2.2 小节的图 m2_specialize。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python m2_specialize_fig.py
# 输入:../m2_specialize.json(先跑 m2_specialize.py)。
from base import *
from chk import chk
import json
r=json.load(open('../m2_specialize.json'))
fig,axs=plt.subplots(1,3,figsize=(15,4.6))
ax=axs[0]; t=r['two']
s=[a[0] for a in t]
ax.plot(s,[100*a[1] for a in t],'-o',color=RED,label='正数 x 送去专家 A')
ax.plot(s,[100*a[2] for a in t],'-o',color=BLUE,label='负数 x 送去专家 A')
ax.set_title('2 个专家,两类输入',fontsize=12); ax.set_xlabel('训练步数',fontsize=11); ax.set_ylabel('送去专家 A 的比例(%)',fontsize=11)
ax.set_ylim(-5,115); ax.legend(fontsize=10.5,loc='center right',frameon=False); clean(ax)
cols=[GRAY,ORG,BLUE,GREEN]
for ax,key,tt in [(axs[1],'four_0.0','4 个专家,不加均衡损失'),(axs[2],'four_0.1','4 个专家,加均衡损失(α=0.1)')]:
    d=r[key]; s=[a[0] for a in d]
    for i in range(4):
        ax.plot(s,[100*a[1][i] for a in d],'-o',color=cols[i],label=f'专家{i}')
    ax.axhline(25,color='#6b7280',ls='--',lw=1); ax.text(610,26.5 if key=='four_0.0' else 2,'虚线:平均 25%',fontsize=10.5,color='#6b7280',ha='right')
    ax.set_ylim(-5,100); ax.set_title(tt,fontsize=12); ax.set_xlabel('训练步数',fontsize=11); ax.set_ylabel('分到的 token 比例(%)',fontsize=11); clean(ax)
axs[1].legend(fontsize=10.5,loc='upper left',frameon=False,ncol=2)
fig.tight_layout(); chk(fig); fig.savefig('m2_specialize.png')
