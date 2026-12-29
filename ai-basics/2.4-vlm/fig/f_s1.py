# 对应文章:第一节的图 s1_arch(1.3)、s1_seq(1.4)、s1_tokens(1.5)。
# 来源:写文章时的原始画图脚本;token 数来自 tpl.py 的输出。
# 运行:cd fig 后 python f_s1.py。
# 输入:../coco1000.jpg;输出 s1_arch.png、s1_seq.png、s1_tokens.png。
from base import *
from chk import chk
from PIL import Image
img = Image.open('../coco1000.jpg').convert('RGB')

# ---- s1_arch ----
fig = plt.figure(figsize=(13, 5.2))
ax0 = fig.add_axes([0.0, 0.12, 0.26, 0.76])
sq = Image.new('RGB', (640, 640), (122, 116, 104)); sq.paste(img, (0, 80))
im = np.asarray(sq.resize((336, 336)))
ax0.imshow(im)
for k in range(0, 337, 14):
    ax0.axhline(k - .5, color='white', lw=0.5); ax0.axvline(k - .5, color='white', lw=0.5)
ax0.set_xticks([]); ax0.set_yticks([])
ax0.set_title('补边成正方形再缩放到 336×336\n每格 14×14 像素,24×24=576 格', fontsize=11)
ax = fig.add_axes([0.27, 0.0, 0.73, 1.0]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
box(ax, 0.2, 3.3, 1.8, 1.4, '视觉编码器\nCLIP ViT-L/14\n(眼睛)', BLUE, fs=11, fc='#eff6ff')
box(ax, 2.7, 3.3, 1.7, 1.4, '去掉 CLS\n576 个块向量\n每个 1024 维', GRAY, fs=11)
box(ax, 5.0, 3.3, 1.8, 1.4, '投影层\n两层 MLP\n(翻译)', ORG, fs=11, fc='#fff7ed')
box(ax, 7.4, 3.3, 1.8, 1.4, '576 个向量\n每个 4096 维', GRAY, fs=11)
arr(ax, 2.0, 4.0, 2.7, 4.0); arr(ax, 4.4, 4.0, 5.0, 4.0); arr(ax, 6.8, 4.0, 7.4, 4.0)
box(ax, 5.0, 0.9, 1.8, 1.2, '文字 token\n查词向量表\n每个 4096 维', GREEN, fs=11, fc='#f0fdf4')
ax.text(5.9, 2.45, '「图里有几个人…」', ha='center', fontsize=11, color='#374151')
box(ax, 7.4, 0.9, 2.4, 1.2, '拼成一个序列\n交给 LLM(Vicuna)', PUR, fs=11, fc='#f5f3ff')
arr(ax, 8.3, 3.3, 8.3, 2.1); arr(ax, 6.8, 1.5, 7.4, 1.5)
arr(ax, -0.15, 4.0, 0.2, 4.0)
chk(fig); fig.savefig('s1_arch.png'); plt.close(fig)

# ---- s1_seq ----
fig, ax = plt.subplots(figsize=(12, 2.6))
segs = [('system 和 user 开头', 14, GREEN), ('vision_start', 1, ORG),
        ('391 个 image_pad(图像向量换进来的位置)', 391, BLUE),
        ('vision_end', 1, ORG), ('问题和结尾', 13, GREEN)]
x = 0
for name, n, c in segs:
    ax.barh(0, n, left=x, color=c, height=0.5, edgecolor='white')
    x += n
ax.text(7, 0.45, '开头 14 个', ha='center', fontsize=10.5, color=GREEN)
ax.text(15 + 391 / 2, 0, '391 个 <|image_pad|>:程序把这些位置换成图像向量', ha='center', va='center', fontsize=11, color='white')
ax.text(413, 0.45, '问题和结尾 13 个', ha='center', fontsize=10.5, color=GREEN)
ax.text(15, -0.5, '↑ vision_start', ha='left', fontsize=10.5, color=ORG)
ax.text(407, -0.5, 'vision_end ↑', ha='right', fontsize=10.5, color=ORG)
ax.set_xlim(0, 420); ax.set_ylim(-0.8, 0.8); ax.set_yticks([])
ax.set_xlabel('序列中的位置(共 420 个 token)', fontsize=11); clean(ax); ax.spines['left'].set_visible(False)
chk(fig); fig.savefig('s1_seq.png'); plt.close(fig)

# ---- s1_tokens ----
labs = ['224×224', '336×336', '640×480\n(本篇照片)', '1280×960', '1920×1080', '4032×3024\n(手机原图)']
qw = [64, 144, 391, 1564, 2691, 15552]
fig, ax = plt.subplots(figsize=(10, 4.2))
xs = np.arange(len(labs))
b = ax.bar(xs, qw, color=BLUE, width=0.6, label='Qwen2-VL(随尺寸变)')
ax.axhline(576, color=RED, ls='--', lw=1.6)
ax.text(-0.3, 576 * 1.3, 'LLaVA-1.5 固定 576', color=RED, fontsize=11, ha='left')
ax.text(-0.3, 25000, '蓝柱:Qwen2-VL-2B(动态分辨率)', color=BLUE, fontsize=11, ha='left')
for xi, v in zip(xs, qw):
    # 391 的柱顶靠近 576 的虚线,把标注放进柱内。
    if v == 391:
        ax.text(xi, v * 0.9, f'{v:,}', ha='center', va='top', color='white', fontsize=11)
    else:
        ax.text(xi, v * 1.12, f'{v:,}', ha='center', fontsize=11)
ax.set_yscale('log'); ax.set_ylim(30, 60000)
ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=10.5)
ax.set_ylabel('送进 LLM 的图像向量数\n(不含边界符,对数刻度)', fontsize=11); clean(ax)
chk(fig); fig.savefig('s1_tokens.png'); plt.close(fig)
