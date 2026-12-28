# 对应文章:第二节的图 w2_loop(2.3)和 w2_emerge(2.4)。w2_emerge 的数是读 R1 论文 v1 图估的近似值。
# 运行:cd fig; python w2_figs.py
from base import *
from chk import chk
# ---- w2_loop:一轮训练的流程 ----
fig,ax=plt.subplots(figsize=(10,3.9)); ax.set_xlim(0,10); ax.set_ylim(0.6,4.3); ax.axis('off')
box(ax,0.1,3.2,2.0,1.0,'① 取一道题\n(有标准答案)',BLUE)
box(ax,2.6,3.2,2.5,1.0,'② 模型写 16 份\n<think>…</think>+答案',BLUE)
box(ax,5.5,3.2,2.0,1.0,'③ 程序判分\n对=1 错=0',GREEN)
box(ax,7.9,3.2,2.0,1.0,'④ 算这道题\n16 份的平均分',GREEN)
box(ax,5.0,0.8,4.9,1.3,'⑤ 比平均高的回答:每个 token 概率调高\n比平均低的回答:每个 token 概率调低',ORG)
box(ax,0.6,0.8,3.4,1.3,'⑥ 换下一批题\n(每步 32 道,共约 1 万步)',PUR)
arr(ax,2.1,3.7,2.6,3.7); arr(ax,5.1,3.7,5.5,3.7); arr(ax,7.5,3.7,7.9,3.7)
arr(ax,8.9,3.2,8.9,2.1); arr(ax,5.0,1.45,4.0,1.45); arr(ax,1.1,2.1,1.1,3.2)
ax.text(5,2.65,'全程没有人写的推理示范:模型只知道每份回答「对还是错」',ha='center',fontsize=11.5,color=RED)
chk(fig); fig.savefig('w2_loop.png'); plt.close(fig)
# ---- w2_emerge:长度和准确率随步数 ----
L=[(0,550),(200,450),(400,950),(800,1300),(1200,1500),(1600,1900),(2000,2300),(2400,2600),(2800,3300),(3200,3400),(3600,3800),(4000,4300),(4400,4800),(4800,5000),(5200,5800),(5600,5400),(6000,5600),(6400,5700),(6800,6500),(7200,6800),(7600,8000),(8000,8800),(8400,9500)]
import numpy as _n
_xs=_n.linspace(0,8400,30)
A=list(zip(_xs,15.6+(71.0-15.6)*(1-_n.exp(-_xs/3500))/(1-_n.exp(-8400/3500))))
fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.2))
x,y=zip(*L); a1.plot(x,y,color=BLUE,lw=2.2,marker='o',ms=3.5); clean(a1)
a1.set_xlabel('训练步数',fontsize=11); a1.set_ylabel('平均每份回答的 token 数',fontsize=11)
a1.set_title('回答越写越长:约 500 → 约 9,500',fontsize=12)
a1.grid(True,color='#e5e7eb'); a1.set_ylim(0,11000); a1.set_xlim(-200,8800); a1.set_xticks([0,2000,4000,6000,8000])
x,y=zip(*A); a2.plot(x,y,color=GREEN,lw=2.2,ls='-'); a2.plot([0,8400],[15.6,71.0],'o',color=GREEN,ms=7); a2.text(250,11,'15.6%',fontsize=10.5); a2.text(7000,62,'71.0%',fontsize=10.5); clean(a2)
a2.axhline(74.4,color=GRAY,ls='--',lw=1.4); a2.text(300,76.5,'o1-0912:74.4%',color='#4b5563',fontsize=10.5)
a2.set_xlabel('训练步数',fontsize=11); a2.set_ylabel('AIME 2024 pass@1(%)',fontsize=11)
a2.set_title('准确率跟着上升:15.6% → 71.0%',fontsize=12); a2.set_ylim(0,85); a2.set_xlim(-200,8800); a2.set_xticks([0,2000,4000,6000,8000]); a2.grid(True,color='#e5e7eb')
fig.text(0.5,-0.04,'左图:读图近似值,取自 R1 论文 v1 的 Figure 3;右图:示意曲线,只有两端 15.6%、71.0% 是论文原文数字,趋势取自 Figure 2',ha='center',fontsize=10.5,color='#4b5563')
fig.tight_layout(); fig.subplots_adjust(wspace=0.32); chk(fig); fig.savefig('w2_emerge.png'); plt.close(fig)
