# 对应文章:第三节 3.1(s3_data)、3.3(s3_attn)、3.4(s3_pos)的三张图。
# 来源:写文章时的原始脚本;3.1 的数字手抄自 ViT 论文表 5、表 2 和 BiT 论文表 2。
# 运行:python fig_s3.py(先跑 vit_infer.py 得到 vit_out.npz;需要同目录的 base.py、chk.py)。
# 输入:vit_out.npz;输出 s3_data.png、s3_attn.png、s3_pos.png。
import sys; sys.path.insert(0,".")
from base import *
from chk import chk
d=np.load("vit_out.npz" if __import__("os").path.exists("vit_out.npz") else "../vit_out.npz")
from PIL import Image
# 1. s3_data
fig,ax=plt.subplots(figsize=(8,4.4))
ds=['ImageNet-1k\n130 万张','ImageNet-21k\n1400 万张','JFT-300M\n3 亿张']
vals={'ResNet(BiT,152x4)':[81.30,85.39,87.54],'ViT-B/16':[77.91,83.97,84.15],'ViT-L/16':[76.53,85.15,87.12]}
cols=[GRAY,BLUE,RED]; w=0.26
for k,(n,v) in enumerate(vals.items()):
    xs=np.arange(3)+(k-1)*w
    ax.bar(xs,v,w,color=cols[k],label=n)
    for x,y in zip(xs,v): ax.text(x,y+0.25,f'{y:.1f}',ha='center',fontsize=10.5)
ax.set_xticks(range(3));ax.set_xticklabels(ds,fontsize=11)
ax.set_ylim(72,90.5);ax.set_ylabel('ImageNet top-1 准确率 %',fontsize=11)
ax.legend(fontsize=10.5,loc='upper left',ncol=3,frameon=False)
ax.set_title('三种预训练数据下的 ImageNet 准确率(不同论文的近似对照)',fontsize=12)
clean(ax); chk(fig); fig.savefig('s3_data.png')
# 2. s3_attn
fig,axs=plt.subplots(3,3,figsize=(9,9.6))
names={'cat':'猫:tabby 0.576','dog':'狗:golden retriever 0.961','bike':'自行车:tricycle 0.866'}
for i,k in enumerate(['cat','dog','bike']):
    im=d[k+'_img']
    for j,(m,t) in enumerate([(None,names[k]),('last','最后一层 CLS 注意力'),('roll','12 层连乘(rollout)')]):
        a=axs[i,j]; a.imshow(im)
        if m:
            h=d[f'{k}_{m}']; h=(h-h.min())/(h.max()-h.min())
            h=np.array(Image.fromarray((h*255).astype(np.uint8)).resize((224,224),Image.BILINEAR))/255
            a.imshow(h,cmap='jet',alpha=0.5)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(t,fontsize=11); a.axis('off')
fig.suptitle('每幅热图独立调色:红色表示该面板内相对较高的权重\n14×14 块插值放大,不能按像素读边界或按颜色跨图比数值', fontsize=12)
fig.tight_layout(rect=[0,0,1,0.94]); chk(fig); fig.savefig('s3_attn.png')
# 3. s3_pos
S=d['pos_sim']
fig=plt.figure(figsize=(10,5))
gs=fig.add_gridspec(1,2,width_ratios=[1,1.05])
ax=fig.add_subplot(gs[0]); big=np.zeros((14*15,14*15))*np.nan
for r in range(14):
    for c in range(14):
        big[r*15:r*15+14,c*15:c*15+14]=S[r*14+c].reshape(14,14)
ax.imshow(big,cmap='viridis',vmin=-1,vmax=1); ax.axis('off')
ax.set_title('196 个小方格:第 r 行第 c 列的方格\n= 位置 (r,c) 和所有位置的余弦相似度',fontsize=11)
ax2=fig.add_subplot(gs[1]); im2=ax2.imshow(S[7*14+7].reshape(14,14),cmap='viridis',vmin=-1,vmax=1)
ax2.add_patch(Rectangle((6.5,6.5),1,1,fill=False,ec='white',lw=2.5))
ax2.set_title('放大一格:位置 (7,7)(白框)\n和其余 195 个位置有多像',fontsize=11)
ax2.set_xticks(range(0,14,2));ax2.set_yticks(range(0,14,2))
ax2.set_xlabel('列',fontsize=11);ax2.set_ylabel('行',fontsize=11)
cb=fig.colorbar(im2,ax=ax2,fraction=0.046);cb.set_label('余弦相似度',fontsize=11)
fig.tight_layout(); chk(fig); fig.savefig('s3_pos.png')
