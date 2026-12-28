# 对应文章:2.1 小节的图 a_moe(手设路由结果的示意图)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在 fig 目录下 python a_moe.py,生成 a_moe.png。
# 输入:无。
from base import *
from chk import chk
fig,(a,b)=plt.subplots(1,2,figsize=(13,6.2),gridspec_kw={'width_ratios':[1,2.3]})
toks=['词1','词2','词3','词4']
route=[[7,8],[4,6],[4,6],[1,6]]  # 手设,1开始编号
a.set_xlim(0,4);a.set_ylim(0,7);a.axis('off');a.set_title('稠密前馈层:每个词都过同一个大 MLP',fontsize=11.5)
for i,t in enumerate(toks):
    y=0.5+i*1.0
    box(a,0.1,y,0.9,0.7,t,BLUE,10.5); arr(a,1.1,y+0.35,1.9,3.0+ (i-1.5)*0.2)
box(a,1.9,1.2,1.2,3.6,'前馈层\n(全部参数\n都参与)',RED,10.5)
b.set_xlim(0,10);b.set_ylim(0,7);b.axis('off');b.set_title('MoE 层:路由器给每个词挑 top-2 个专家',fontsize=11.5)
ty=[1.2,2.5,3.8,5.1]
for i,t in enumerate(toks): box(b,0.1,ty[i]-0.3,0.9,0.7,t,BLUE,10.5)
box(b,1.7,0.9,1.0,4.5,'路由器',ORG,10.5)
for i in range(4): arr(b,1.1,ty[i],1.7,ty[i],GRAY)
xs=[3.5+j*0.78 for j in range(8)]
for j in range(8):
    used=any(j+1 in r for r in route)
    box(b,xs[j]-0.33,5.9,0.66,0.7,f'E{j+1}',GREEN if used else GRAY,10.5)
cols=[BLUE,RED,PUR,ORG]
for i,r in enumerate(route):
    for e in r:
        b.annotate('',xy=(xs[e-1]+(i-1.5)*0.08,5.9),xytext=(2.7,ty[i]),arrowprops=dict(arrowstyle='-|>',color=cols[i],lw=1.8))
b.text(6.3,0.35,'手设的路由结果:词1→E7,E8  词2、词3→E4,E6  词4→E1,E6\n灰色专家(E2,E3,E5)这一批没人用',ha='center',fontsize=10.5)
plt.savefig('a_moe.png');chk(fig)
