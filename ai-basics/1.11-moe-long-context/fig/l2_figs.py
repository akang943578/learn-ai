# 对应文章:5.2、5.3 小节的图 l2_interp、l2_stack。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python l2_figs.py
# 输入:无。
from base import *
from chk import chk
import numpy as np
# l2_interp:两把尺子
fig,ax=plt.subplots(figsize=(10,3.6))
ax.set_xlim(-1500,9000);ax.set_ylim(-0.6,3.0);ax.axis('off')
ax.add_patch(Rectangle((0,1.95),2048,0.3,fc='#dcfce7',ec=GREEN,lw=1.5))
ax.text(1024,2.4,'训练见过的刻度 0~2048',ha='center',fontsize=11,color=GREEN)
ax.add_patch(Rectangle((2048,1.95),6144,0.3,fc='#fee2e2',ec=RED,lw=1.5,ls='--'))
ax.text(5120,2.4,'直接外推:2048~8191 是没见过的刻度',ha='center',fontsize=11,color=RED)
ax.text(-1450,2.05,'直接外推',fontsize=11)
ax.add_patch(Rectangle((0,0.45),2048,0.3,fc='#dcfce7',ec=GREEN,lw=1.5))
ax.text(-1450,0.55,'位置插值',fontsize=11)
for m in [100,2047,6000,8191]:
    ax.plot([m,m],[1.95,2.25],color='k',lw=1.2)
    ax.annotate('',xy=(m/4,0.75),xytext=(m,1.95),arrowprops=dict(arrowstyle='-|>',color=GRAY,lw=1.2))
for k,(m,y) in enumerate([(100,0.15),(2047,-0.35),(6000,0.15),(8191,-0.35)]):
    ax.plot([m/4,m/4],[0.45,y+0.2],color=GRAY,lw=0.8,ls=':')
    ax.text(m/4,y,'%g'%(m/4),ha='center',va='center',fontsize=10.5)
for m,y in [(100,1.7),(2047,1.7),(6000,1.7),(8191,1.7)]:
    ax.text(m+(150 if m==100 else 0),y,'%d'%m,ha='left' if m==100 else 'center',fontsize=10.5)
ax.text(3600,0.95,'每个位置 ÷4,全部落回 0~2048',fontsize=11,color='#374151')
chk(fig);plt.savefig('l2_interp.png');plt.close()
# l2_stack:滑动窗口层叠
T=12;W=4
fig,ax=plt.subplots(figsize=(10,4.4))
ax.set_xlim(-2.2,T);ax.set_ylim(-0.7,3.9);ax.axis('off')
reach={0:{11}}
for l in range(1,4):
    reach[l]={j for i in reach[l-1] for j in range(max(0,i-W+1),i+1)}
for l in range(4):
    y=3-l
    name='第 3 层输出' if l==0 else ('输入 token' if l==3 else '第 %d 层输出'%(3-l))
    ax.text(-2.1,y,name,va='center',fontsize=10.5)
    for t in range(T):
        on=t in reach[l]
        ax.add_patch(Rectangle((t-0.38,y-0.25),0.76,0.5,fc=('#bfdbfe' if on else 'white'),ec=(BLUE if on else GRAY),lw=1.3))
        ax.text(t,y,str(t),ha='center',va='center',fontsize=10.5)
    if l<3:
        lo=min(reach[l+1])
        ax.annotate('',xy=(lo,y-1+0.27),xytext=(min(reach[l]),y-0.27),arrowprops=dict(arrowstyle='-|>',color=ORG,lw=1.4))
ax.text(5.5,-0.62,'W=4:每层只往回看 4 个(含自己),3 层后 token 11 能用到 2~11 共 10 个',ha='center',fontsize=10.5,color='#374151')
chk(fig);plt.savefig('l2_stack.png');plt.close()
