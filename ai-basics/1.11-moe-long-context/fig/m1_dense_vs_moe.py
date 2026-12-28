# 对应文章:1.2 小节的图 m1_dense_vs_moe。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python m1_dense_vs_moe.py
# 输入:无。
from base import *
from chk import chk
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1,2.2]})
for ax in (a,b): ax.axis('off')
a.set_xlim(0,4);a.set_ylim(0,6.4)
a.set_title('稠密:一个前馈层,每个 token 都算它',fontsize=12)
box(a,0.2,0.6,1.2,0.8,'token',BLUE,11)
arr(a,1.45,1.0,1.95,2.6)
box(a,1.9,1.9,1.8,2.6,'前馈层\n4,722,432\n个参数',RED,11,fc='#fee2e2')
a.text(2.0,5.3,'存储 1 份\n每 token 运算 1 份',ha='center',fontsize=11)
b.set_xlim(0,10);b.set_ylim(0,6.4)
b.set_title('MoE:8 个同样大小的专家,每个 token 只算 2 个',fontsize=12)
box(b,0.1,0.6,1.0,0.8,'token',BLUE,11)
box(b,1.5,0.6,1.3,0.8,'路由器',ORG,11)
arr(b,1.1,1.0,1.5,1.0)
xs=[3.3+j*0.82 for j in range(8)]
lit={3,5}
for j in range(8):
    on=j+1 in lit
    box(b,xs[j],2.4,0.66,1.6,f'E{j+1}',GREEN if on else GRAY,11,fc='#dcfce7' if on else '#f3f4f6')
    if on: arr(b,2.8,1.2,xs[j]+0.33,2.4,GREEN)
b.text(6.4,4.6,'8 个专家都要存:存储约 8 倍',ha='center',fontsize=11)
b.text(6.4,5.3,'这个 token 只算亮着的 E3、E5:运算约 2 倍',ha='center',fontsize=11,color=GREEN)
b.text(6.4,0.75,'选哪 2 个由路由器决定(这里是手设的),第二节讲',ha='center',fontsize=10.5,color='#374151')
plt.savefig('m1_dense_vs_moe.png');chk(fig)
