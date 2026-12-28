# 对应文章:5.1 小节的图 d_rope;另两张 d_interp、d_window 是上一版文章用的,新版换成 fig/l2_figs.py 的 l2_interp、l2_stack。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在 fig 目录下 python d_figs.py,生成三张 png。
# 输入:无,matplotlib。
from base import *
from chk import chk
import numpy as np
# d_rope
q=np.array([1.0,0.5]);k=np.array([0.8,-0.4]);th=0.5
R=lambda v,a:np.array([np.cos(a)*v[0]-np.sin(a)*v[1],np.sin(a)*v[0]+np.cos(a)*v[1]])
fig,axs=plt.subplots(1,2,figsize=(10,4.8))
for ax,(m,n),t in zip(axs,[(1,0),(5,4)],["位置 (m,n)=(1,0),差 1","位置 (m,n)=(5,4),差 1"]):
    axes2d(ax,(-1.6,1.6),(-1.4,1.4))
    vec(ax,q,'#93c5fd','q 原位置',lw=1.6,off=(0.05,-0.18),fs=10.5)
    vec(ax,k,'#fca5a5','k 原位置',lw=1.6,off=(0.05,-0.3),fs=10.5)
    a=R(q,m*th);b=R(k,n*th)
    vec(ax,a,BLUE,'q 转 %d×0.5'%m,off=(0.05,0.08),fs=10.5)
    vec(ax,b,RED,'k 转 %d×0.5'%n,off=(0.05,0.08),fs=10.5)
    ax.set_title(t+",点积 %.4f"%(a@b),fontsize=11.5)
chk(fig);plt.savefig('d_rope.png');plt.close()
# d_interp
d=64;L=512;Lp=2048
i=np.arange(32);t=10000.0**(-2*i/d)
fig,ax=plt.subplots(figsize=(8,4.6))
ax.semilogy(i,2047*t,'o-',color=RED,label='直接外推:位置 0~2047')
ax.semilogy(i,2047*t*L/Lp,'s-',color=GREEN,label='位置插值:位置×L/L\'')
ax.semilogy(i,L*t,'--',color='k',label='训练见过的上限(位置 0~512)')
ax.axhline(2*np.pi,color=GRAY,ls=':');ax.text(0.5,2*np.pi*1.6,'一圈 2π',fontsize=10.5,color='#4b5563')
ax.set_xlabel('维度对编号 i(0 转得最快,31 最慢)',fontsize=11);ax.set_ylabel('最大旋转角(弧度)',fontsize=11)
ax.legend(fontsize=10.5,loc='lower left');clean(ax)
chk(fig);plt.savefig('d_interp.png');plt.close()
# d_window
T=12;W=4
fig,axs=plt.subplots(1,2,figsize=(9,4.6))
for ax,w,t in zip(axs,[None,W],['全因果注意力(看全部过去)','滑动窗口 W=4(只看最近 4 个)']):
    M=np.zeros((T,T))
    for r in range(T):
        for c in range(T):
            if c<=r and (w is None or r-c<w): M[r,c]=1
    ax.imshow(M,cmap='Blues',vmin=0,vmax=1.4)
    ax.set_title('%s\n共 %d 格'%(t,int(M.sum())),fontsize=11)
    ax.set_xlabel('被看的位置(列)',fontsize=10.5);ax.set_ylabel('当前位置(行)',fontsize=10.5)
    ax.set_xticks(range(T));ax.set_yticks(range(T))
plt.tight_layout();chk(fig);plt.savefig('d_window.png');plt.close()
