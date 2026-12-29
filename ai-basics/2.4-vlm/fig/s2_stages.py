# 对应文章:二、它是怎么训练出来的,2.1 小节的图 s2_stages(两阶段训练,哪些冻结、哪些在训)。
# 来源:写文章时的原始画图脚本;数据量、轮数来自 LLaVA-1.5 论文表 7、表 9。
# 运行:python s2_stages.py(在 fig 目录,需要 base.py、chk.py)。
# 输入:无;输出 s2_stages.png。
from base import *
from chk import chk
fig,axs=plt.subplots(2,1,figsize=(9.6,6.4))
cfg=[("第一阶段:特征对齐(558K 图片+描述,1 个 epoch)",False,"LLM 冻结","损失:描述的每个词"),
     ("第二阶段:指令微调(665K 条混合指令,含带图样本和纯文字对话,1 个 epoch)",True,"LLM 在训","损失:只算回答部分")]
for ax,(title,llm,llmt,loss) in zip(axs,cfg):
    ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
    ax.text(0.1,3.65,title,fontsize=13,weight='bold',color='#111827')
    box(ax,0.3,1.2,2.6,1.6,"CLIP ViT-L/14-336\n视觉编码器\n约 3 亿参数",GRAY,fs=10.5,fc='#f3f4f6')
    box(ax,4.3,1.2,2.2,1.6,"投影层\n两层 MLP\n约 2100 万参数",ORG,fs=10.5,fc='#ffedd5')
    box(ax,7.9,1.2,3.8,1.6,"Vicuna-v1.5 LLM\n约 70 亿参数",GREEN if llm else GRAY,fs=10.5,fc='#dcfce7' if llm else '#f3f4f6')
    arr(ax,2.95,2.0,4.25,2.0);arr(ax,6.55,2.0,7.85,2.0)
    ax.text(1.6,0.75,"冻结",ha='center',fontsize=11,color='#4b5563')
    ax.text(5.4,0.75,"在训",ha='center',fontsize=11,color=ORG,weight='bold')
    ax.text(9.8,0.75,llmt,ha='center',fontsize=11,color=GREEN if llm else '#4b5563',weight='bold' if llm else 'normal')
    ax.text(9.8,0.25,loss,ha='center',fontsize=10.5,color='#374151')
fig.text(0.5,0.01,"灰色=参数不动,彩色=反向传播更新。1 个 epoch=整个数据集过一遍。数据量和 epoch 数来自 LLaVA-1.5 论文(arXiv 2310.03744)表 7、表 9",ha='center',fontsize=10.5,color='#4b5563')
plt.tight_layout(rect=(0,0.04,1,1))
chk(fig);fig.savefig('s2_stages.png')
