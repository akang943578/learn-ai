# 对应文章:3.1 小节(注意力格子数、字节数、占一层算量的比例,画 c_cost 图)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python c_cost.py,生成 fig/c_cost.png。
# 输入:无,numpy、matplotlib。几秒。
import sys; sys.path.insert(0,'fig')
from base import *
d,dff,L,h=4096,11008,32,32
print("T 一头分数格子数 float16字节(MiB) | 注意力FLOPs/token/层 | 其余 | 注意力占比")
rows=[]
proj=2*4*d*d; ffn=2*3*d*dff; other=proj+ffn
for T in [1024,4096,32768,131072]:
    cells=T*T; by=cells*2
    att=4*T*d   # QK^T 与 AV 各 2*T*d
    fr=att/(att+other)
    rows.append((T,cells,by,att,fr))
    print(T,cells,by/2**20,att,other,round(fr*100,1))
print("other per token per layer",other,"proj",proj,"ffn",ffn)
Ts=np.array([256*2**i for i in range(0,10)]);att=4*Ts*d;fr=att/(att+other)
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].loglog(Ts,att,'o-',color=RED,label='注意力(与 T 成正比)')
ax[0].axhline(other,color=BLUE,lw=2,label='投影+前馈(与 T 无关)')
ax[0].set_xlabel('上下文长度 T');ax[0].set_ylabel('每 token 每层 FLOPs');ax[0].legend(fontsize=10.5,loc='upper left');clean(ax[0])
ax[1].semilogx(Ts,fr*100,'o-',color=RED);ax[1].set_xlabel('上下文长度 T');ax[1].set_ylabel('注意力占该层算量 %');clean(ax[1])
for T in [4096,32768,131072]:
    f=4*T*d/(4*T*d+other)*100;ax[1].annotate(f'{f:.0f}%',(T,f),textcoords='offset points',xytext=(-26,6),fontsize=10.5)
ax[1].set_ylim(0,100)
plt.tight_layout();plt.savefig('fig/c_cost.png')
from chk import chk; chk(fig)
