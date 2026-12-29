# 对应文章:2.2 开头的全篇路线图 p_map。
# 来源:写文章时的原始画图脚本。
# 运行:cd fig && python p_map.py(需要同目录的 base.py、chk.py)。
# 输入:无;输出 p_map.png。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

fig, ax = plt.subplots(figsize=(14.2, 8.4))
ax.set_xlim(0, 14.2); ax.set_ylim(0, 8.4); ax.axis('off')
cols = [(0.1, "第一节:把图片变成 token", BLUE), (4.85, "第二节:小数据上从零训练", ORG),
        (9.6, "第三节:大数据,以及它在看哪里", GREEN)]
for x, t, c in cols:
    ax.text(x + 2.25, 8.1, t, ha='center', fontsize=12.5, weight='bold', color=c)
steps = [
    [("切成 16×16 的块:196 个 token", "问题:每像素一个 token 有 5 万个,\n分数表 25 亿格,算不动"),
     ("每块 768 个数乘矩阵变成向量", "问题:Transformer 要的是\n长度固定的向量"),
     ("前面加一个 [CLS] 格子", "问题:分类只要一个答案,\n196 块里没有谁能代表全图"),
     ("加上可学习的位置向量", "问题:注意力不管顺序,\n块打乱了它也看不出")],
    [("从零写小 ViT,CIFAR-10 上训练", "问题:ViT 到底能不能认图?"),
     ("和同样大小的小 ResNet 比", "问题:换成 Transformer\n比卷积好还是差?"),
     ("117 步后相差多少", "问题:局部窗口和共享卷积核\n可能怎样帮助学习?"),
     ("patch 4 和 8 怎么选", "问题:块越小越细,\n但 token 多、越慢")],
    [("原论文:数据多到多少才追上", "问题:小数据输给卷积,\n那 ViT 凭什么流行?"),
     ("预训练 ViT 认真实图片", "问题:训好的 ViT\n认得准吗?错在哪?"),
     ("注意力热力图", "问题:哪些块的路径权重较高?\n能据此解释分类吗?"),
     ("位置向量两两比相似度", "问题:去掉 CLS 后的 196 行,\n相邻图块的向量像吗?")],
]
W, H, ys = 4.5, 1.6, [6.1, 4.2, 2.3, 0.4]
for (x, _, c), col in zip(cols, steps):
    for i, ((t, why), y) in enumerate(zip(col, ys)):
        box(ax, x, y, W, H, "", c)
        ax.text(x + W / 2, y + H - 0.36, t, ha='center', va='center', fontsize=11.5, weight='bold', color='#111827')
        ax.text(x + W / 2, y + 0.55, why, ha='center', va='center', fontsize=10.5, color='#4b5563')
        if i < 3: arr(ax, x + W / 2, y - 0.02, x + W / 2, ys[i + 1] + H + 0.02)
arr(ax, 4.62, 1.2, 4.83, 1.2)
arr(ax, 9.37, 1.2, 9.58, 1.2)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
