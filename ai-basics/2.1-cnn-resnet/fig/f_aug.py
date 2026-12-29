"""图 s2_aug(2.1):数据增强,第 0 张猫左右翻转、四周补 4 圈 0 后随机裁回 32×32。读 ../cats.npy,在 fig 目录下运行。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
D = os.path.dirname(os.path.abspath(__file__))
img = np.load(os.path.join(D, '..', 'cats.npy'))[0]
flip = img[:, ::-1]
pad = np.pad(flip, ((4, 4), (4, 4), (0, 0)))
rng = np.random.default_rng(0)
crops = [tuple(rng.integers(0, 9, 2)) for _ in range(3)]
print("裁剪起点(行,列)", crops)
fig, axs = plt.subplots(1, 5, figsize=(16, 3.9))
show = [(img, "原图 32×32"), (flip, "左右翻转"), (pad, "四周补 4 圈 0\n40×40")]
show += [(pad[i:i + 32, j:j + 32], f"随机裁回 32×32\n起点 ({i},{j})") for i, j in crops[:2]]
tc = ['#111827'] * 3 + [RED, BLUE]
for ax, (im, t), c in zip(axs, show, tc):
    ax.imshow(im, interpolation='nearest'); ax.set_title(t, fontsize=11, color=c); ax.axis('off')
for (i, j), col in zip(crops[:2], (RED, BLUE)):
    axs[2].add_patch(Rectangle((j - .5, i - .5), 32, 32, fc='none', ec=col, lw=2))
fig.text(0.5, 0.06, "每批训练图都重新随机翻转、随机裁剪;中间图的红框、蓝框分别是右边红字、蓝字两张的裁剪位置。效果相当于随机平移最多 4 个像素",
         ha='center', fontsize=11, color='#374151')
chk(fig)
fig.savefig(os.path.join(D, 's2_aug.png'))
