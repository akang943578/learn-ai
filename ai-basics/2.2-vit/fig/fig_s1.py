# 对应文章:2.2 第一节 1.2(s1_patch)、1.5(s1_shuffle)、1.6(s1_vit)的三张图。
# 来源:写文章时的原始画图脚本。
# 运行:cd fig && python fig_s1.py(需要同目录的 base.py、chk.py)。
# 输入:../cat224.png;输出 s1_patch.png、s1_shuffle.png、s1_vit.png。
from base import *
from chk import chk
from PIL import Image
im=np.array(Image.open('../cat224.png'))
# s1_patch
fig=plt.figure(figsize=(11,5.2))
ax=fig.add_axes([0.0,0.08,0.42,0.84]); ax.imshow(im)
for k in range(0,225,16): ax.axhline(k-0.5,color='white',lw=0.8); ax.axvline(k-0.5,color='white',lw=0.8)
ax.add_patch(Rectangle((-0.5,-0.5),16,16,ec=RED,fc='none',lw=2.5))
ax.add_patch(Rectangle((16*6-0.5,16*2-0.5),16,16,ec=ORG,fc='none',lw=2.5))
ax.set_xticks([0,16,112,208]);ax.set_xticklabels(['0','16','112','208'],fontsize=10.5);ax.set_yticks([0,16,112,208]);ax.set_yticklabels(['0','16','112','208'],fontsize=10.5)
ax.set_title('224×224 的图,每格 16×16,共 14×14 = 196 块',fontsize=12)
ax2=fig.add_axes([0.47,0.08,0.52,0.84]); ax2.axis('off'); ax2.set_xlim(0,10); ax2.set_ylim(0,10)
ax2.text(0,9.5,'按从左到右、从上到下排成一串(读书的顺序):',fontsize=12)
idx=[0,1,2,3,None,13,14,None,34,None,195]
lab=['0','1','2','3','…','13','14','…','34','…','195']
x0=0
for i,(k,l) in enumerate(zip(idx,lab)):
    if k is None:
        ax2.text(x0+0.3,7.6,'…',fontsize=14,ha='center'); x0+=0.6; continue
    r,c=divmod(k,14); ax2.imshow(im[r*16:r*16+16,c*16:c*16+16],extent=(x0,x0+0.8,7.1,7.9))
    col=RED if k==0 else (ORG if k==34 else GRAY)
    ax2.add_patch(Rectangle((x0,7.1),0.8,0.8,ec=col,fc='none',lw=2))
    ax2.text(x0+0.4,6.6,l,fontsize=10.5,ha='center'); x0+=1.0
ax2.text(0,5.6,'第 0 块(红框,左上角的雪)放大:',fontsize=12)
ax2.imshow(im[0:16,0:16],extent=(0,2.4,2.6,5.0),interpolation='nearest')
ax2.add_patch(Rectangle((0,2.6),2.4,2.4,ec=RED,fc='none',lw=2))
ax2.text(5.6,5.6,'第 34 块(橙框,第 2 行第 6 列):',fontsize=12)
ax2.imshow(im[32:48,96:112],extent=(5.6,8.0,2.6,5.0),interpolation='nearest')
ax2.add_patch(Rectangle((5.6,2.6),2.4,2.4,ec=ORG,fc='none',lw=2))
ax2.text(0,1.6,'每块 16×16 个像素 × 3 个颜色(红绿蓝)= 768 个数',fontsize=12)
ax2.text(0,0.0,'行列从 0 数起:k÷14 的整数部分是行,余数是列\n例:34÷14=2 余 6,第 2 行第 6 列',fontsize=11,color='#374151')
chk(fig); fig.savefig('s1_patch.png'); plt.close(fig)
# s1_shuffle
rng=np.random.default_rng(0); perm=rng.permutation(196)
P=im.reshape(14,16,14,16,3).transpose(0,2,1,3,4).reshape(196,16,16,3)
sh=P[perm].reshape(14,14,16,16,3).transpose(0,2,1,3,4).reshape(224,224,3)
fig,axs=plt.subplots(1,2,figsize=(8.4,4.6))
axs[0].imshow(im);axs[0].set_title('原图:196 块按原位置',fontsize=12)
axs[1].imshow(sh);axs[1].set_title('同样 196 块,随机打乱位置',fontsize=12)
for a in axs: a.axis('off')
fig.text(0.5,0.02,'没有位置信息时,注意力看这两张图得到的是同一组块(只是换了顺序)',ha='center',fontsize=11.5)
chk(fig); fig.savefig('s1_shuffle.png'); plt.close(fig)
# s1_vit
fig,ax=plt.subplots(figsize=(9.6,5.4)); ax.axis('off'); ax.set_xlim(0,9.6); ax.set_ylim(0.85,6.25)
ax.imshow(im,extent=(0.1,1.9,4.4,6.2))
for k in range(1,14):
    ax.plot([0.1+k*1.8/14]*2,[4.4,6.2],color='white',lw=0.5); ax.plot([0.1,1.9],[4.4+k*1.8/14]*2,color='white',lw=0.5)
ax.text(1.0,4.05,'① 切块',ha='center',fontsize=11.5)
ax.text(1.0,3.6,'3×224×224',ha='center',fontsize=10.5,color='#374151')
steps=[(2.6,'② 拉平 + 乘矩阵\n(= 步长 16 的卷积)','196×768',BLUE),
       (5.0,'③ 前面加 [CLS]\n再加位置向量','197×768',ORG),
       (7.4,'④ Transformer\n编码器 12 层\n每层 12 个头','197×768',PUR)]
for x,t,s,c in steps:
    box(ax,x,4.6,2.0,1.4,t,c,fs=11); ax.text(x+1.0,4.05,s,ha='center',fontsize=10.5,color='#374151')
arr(ax,1.95,5.3,2.55,5.3);arr(ax,4.65,5.3,4.95,5.3);arr(ax,7.05,5.3,7.35,5.3)
box(ax,7.4,1.6,2.0,1.2,'⑤ 只取第 0 格\n(CLS)的输出',GREEN,fs=11)
box(ax,4.6,1.6,2.0,1.2,'⑥ 分类头\n768 → 1000',RED,fs=11)
ax.text(5.6,1.15,'1000 个分数',ha='center',fontsize=10.5,color='#374151')
ax.text(8.4,1.15,'768',ha='center',fontsize=10.5,color='#374151')
arr(ax,8.4,3.75,8.4,2.85);arr(ax,7.35,2.2,6.65,2.2)
ax.text(1.0,2.2,'⑦ 取分数最高的\n类别当答案',ha='center',fontsize=11.5); arr(ax,4.55,2.2,1.9,2.2)
chk(fig); fig.savefig('s1_vit.png'); plt.close(fig)
