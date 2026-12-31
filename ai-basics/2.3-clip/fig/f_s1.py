# 对应文章:2.3 第一节的图 s1_giraffe、s1_space、s1_two_towers。
# 来源:写文章时的原始脚本。
# 运行:cd fig && python f_s1.py。
# 输入:../giraffe.jpg;数字来自 ../fixed_class.out、../shapes.out，s1_space 用手设角度演示余弦。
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

# ---------- s1_space:用二维单位向量演示余弦如何比较图和话 ----------
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))
fig.suptitle('同一张猫照片，分别和两句话比较', fontsize=15, weight='bold')
for ax, sentence, degrees, title in zip(axes, ['a photo of a cat.', 'a photo of a giraffe.'],
                                       [25, 110], ['配对：描述猫', '不配对：描述长颈鹿']):
    angle = math.radians(degrees)
    x, y = math.cos(angle), math.sin(angle)
    ax.set(xlim=(-0.85, 1.55), ylim=(-0.46, 1.36), aspect='equal')
    ax.axis('off')
    ax.set_title(title, fontsize=12, color='#374151')
    ax.plot([0, 1], [0, 0], color=BLUE, lw=2.5)
    ax.plot([0, x], [0, y], color=RED, lw=2.5)
    ax.scatter(1, 0, marker='s', s=115, color=BLUE, zorder=3)
    ax.scatter(x, y, marker='o', s=115, color=RED, zorder=3)
    ax.scatter(0, 0, s=22, color='#374151', zorder=3)
    ax.add_patch(Arc((0, 0), 0.66, 0.66, theta1=0, theta2=degrees, ec='#64748b', lw=1.5))
    ax.text(1, -0.12, '猫照片', ha='center', va='top', color=BLUE, fontsize=11)
    ax.text(x, y + 0.13, sentence, ha='center', color=RED, fontsize=11)
    ax.text(0.35, -0.37, f'夹角 {degrees}°，余弦相似度 {x:.2f}', ha='center', fontsize=11)
fig.text(0.5, 0.06, '蓝方块是图片向量的端点，红圆点是句子向量的端点。黑点是共同起点，灰弧标夹角。\n这里用手设的二维单位向量说明算法；实际 CLIP 比较的是 512 维向量的方向。', ha='center', fontsize=10.5, color='#374151')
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
