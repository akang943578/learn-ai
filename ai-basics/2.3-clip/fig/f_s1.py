# 对应文章:2.3 第一节的图 s1_giraffe、s1_space、s1_two_towers。
# 来源:写文章时的原始脚本。
# 运行:cd fig && python f_s1.py。
# 输入:../giraffe.jpg;数字来自 ../fixed_class.out、../shapes.out,s1_space 的点是手摆的示意。
from base import *
from chk import chk
from PIL import Image

img = Image.open('../giraffe.jpg')

# ---------- s1_giraffe:长颈鹿 + ResNet-18 的 top-3 ----------
fig = plt.figure(figsize=(9.5, 4.2))
a1 = fig.add_axes([0.0, 0.05, 0.28, 0.9]); a1.imshow(img); a1.axis('off')
a1.set_title('输入:一张长颈鹿照片', fontsize=11.5)
a2 = fig.add_axes([0.47, 0.2, 0.5, 0.65])
names = ['rock python\n(岩蟒)', 'peacock\n(孔雀)', 'ruffed grouse\n(披肩榛鸡)']
vals = [0.253, 0.130, 0.108]
a2.barh(range(3)[::-1], vals, color=[RED, ORG, ORG], height=0.55)
for i, v in enumerate(vals):
    a2.text(v + 0.006, 2 - i, f'{v:.3f}', va='center', fontsize=11)
a2.set_yticks(range(3)[::-1]); a2.set_yticklabels(names, fontsize=11)
a2.set_xlim(0, 0.34); a2.set_xlabel('ResNet-18 给的概率(1000 类合计为 1)', fontsize=11)
a2.set_title('前 3 名没有一个是长颈鹿:1000 类里根本没有 giraffe', fontsize=11.5)
clean(a2)
chk(fig); fig.savefig('s1_giraffe.png'); plt.close(fig)

# ---------- s1_space:共享空间示意(手摆的二维点) ----------
fig, ax = plt.subplots(figsize=(7.2, 5.2))
pts = {'长颈鹿': (2.0, 1.6), '猫': (-2.6, 1.6), '汽车': (0.2, -2.4)}
off = {'长颈鹿': (0.6, 0.5), '猫': (0.6, 0.5), '汽车': (0.6, 0.5)}
for k, (x, y) in pts.items():
    dx, dy = off[k]
    ax.scatter([x], [y], s=170, marker='s', color=BLUE, zorder=3)
    ax.scatter([x + dx], [y + dy], s=170, marker='o', color=RED, zorder=3)
    ax.text(x, y - 0.65, f'{k}照片', fontsize=11, color=BLUE, ha='center')
    ax.text(x + dx, y + dy + 0.35, f'"a photo of a ..."\n描述{k}的句子',
            fontsize=10.5, color=RED, ha='center', va='bottom')
ax.annotate('', xy=(-2.25, 1.6), xytext=(1.65, 1.6),
            arrowprops=dict(arrowstyle='<->', color=GRAY, lw=1.3, ls='--'))
ax.text(-0.3, 1.75, '不配对:远', fontsize=11, color='#4b5563', ha='center')
ax.text(2.95, 1.4, '配对:近', fontsize=11, color='#4b5563')
ax.scatter([], [], marker='s', color=BLUE, label='图片的向量')
ax.scatter([], [], marker='o', color=RED, label='句子的向量')
ax.legend(loc='lower left', fontsize=10.5, frameon=False)
ax.set_xlim(-4.2, 4.6); ax.set_ylim(-3.6, 4.6); ax.set_aspect('equal')
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_color('#d1d5db')
ax.set_title('同一个空间里(示意,真实是 512 维)', fontsize=11.5)
chk(fig); fig.savefig('s1_space.png'); plt.close(fig)

# ---------- s1_two_towers:两个编码器 + 两个投影矩阵 ----------
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.set_xlim(0, 11); ax.set_ylim(0, 4.8); ax.axis('off')
th = fig.add_axes([0.03, 0.56, 0.08, 0.36]); th.imshow(img); th.axis('off')
ax.text(0.65, 4.65, '图片 [3,224,224]', fontsize=10.5, ha='center')
ax.text(0.65, 1.15, '"a photo of a\ngiraffe."', fontsize=10.5, ha='center', va='center')
ax.text(0.65, 0.35, 'token 编号 [8]', fontsize=10.5, ha='center')
for y, c, enc, d1, W in [(3.3, BLUE, '图像编码器\nViT-B/32\n(2.2 讲)', '向量 [768]', 'W_img\n[768,512]'),
                         (0.8, RED, '文本编码器\nTransformer\n(1.5 讲)', '向量 [512]', 'W_txt\n[512,512]')]:
    arr(ax, 1.35, y, 1.8, y)
    box(ax, 1.85, y - 0.6, 1.9, 1.2, enc, c, fs=10.5)
    arr(ax, 3.8, y, 4.3, y)
    ax.text(4.95, y, d1, fontsize=10.5, ha='center', va='center')
    arr(ax, 5.6, y, 6.05, y)
    box(ax, 6.1, y - 0.5, 1.3, 1.0, W, c, fs=10.5, fc='#f9fafb')
    arr(ax, 7.45, y, 7.9, y)
    ax.text(8.55, y, '向量 [512]\n除以长度', fontsize=10.5, ha='center', va='center')
arr(ax, 9.2, 3.1, 9.55, 2.35); arr(ax, 9.2, 1.0, 9.55, 1.75)
box(ax, 9.4, 1.6, 1.5, 0.9, '余弦相似度\n(1.3 讲)', GREEN, fs=10.5)
ax.text(6.75, 4.35, '各乘一个矩阵,\n投到同一个 512 维', fontsize=10.5, ha='center', color='#374151')
chk(fig); fig.savefig('s1_two_towers.png'); plt.close(fig)
