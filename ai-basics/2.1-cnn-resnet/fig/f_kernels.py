"""画 s1_pixels、s1_kernels、s1_shift(第一节),读 ../cats.npy。在 fig 目录下运行。"""
import sys; sys.path.insert(0, '.')
from base import *
from chk import chk
import torch, torch.nn.functional as F
X = np.load('../cats.npy'); img = X[0]
g = torch.tensor(img).float().mean(-1)[None, None]
K = {'竖边核': [[-1, 0, 1]] * 3,
     '横边核': [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
     '模糊核': [[1 / 9] * 3] * 3}

# s1_pixels:原图 + 放大的左上 6×6 像素格
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw=dict(width_ratios=[1, 1]))
ax[0].imshow(img, interpolation='nearest')
ax[0].add_patch(Rectangle((-0.5, -0.5), 6, 6, ec=RED, fc='none', lw=2))
ax[0].set_title('CIFAR-10 测试集第 0 张(32×32)', fontsize=11)
ax[0].set_xticks([0, 31]); ax[0].set_yticks([0, 31])
ax[1].imshow(img[:6, :6], interpolation='nearest')
for r in range(6):
    for c in range(6):
        ax[1].text(c, r, str(img[r, c, 0]), ha='center', va='center', fontsize=10.5,
                   color='white', bbox=dict(fc='black', alpha=0.45, pad=1, lw=0))
ax[1].set_title('红框放大:每格写的是红通道的值', fontsize=11)
ax[1].set_xticks([]); ax[1].set_yticks([])
chk(fig); fig.savefig('s1_pixels.png'); plt.close(fig)

# s1_kernels
fig, ax = plt.subplots(1, 4, figsize=(12, 4.1))
fig.subplots_adjust(bottom=0.29, top=0.9)
ax[0].imshow(g[0, 0], cmap='gray'); ax[0].set_title('输入:灰度猫图', fontsize=11)
for a, (n, k) in zip(ax[1:], K.items()):
    o = F.conv2d(g, torch.tensor(k).float()[None, None], padding=1)[0, 0]
    o = o[1:-1, 1:-1]   # 裁掉最外一圈:那里挨着补的 0,会出现不是猫的假边
    if n == '模糊核':
        a.imshow(o, cmap='gray')
    else:
        v = o.abs().max().item(); a.imshow(o, cmap='bwr', vmin=-v, vmax=v)
    a.set_title(n, fontsize=11)
for a in ax: a.axis('off')
fig.text(0.5, 0.19, '中间两图：红表示右比左亮（横边核是下比上亮）；蓝表示方向相反；近白表示该方向的净差接近零。',
         ha='center', fontsize=10.5)
fig.text(0.5, 0.11, '两张差值图分别定色标，深浅只在同一张里比较。最右是灰度图：越亮，邻域平均亮度越高。',
         ha='center', fontsize=10.5)
fig.text(0.5, 0.03, '三张输出图各裁掉最外一圈，只显示不受补零影响的 30×30 个位置。',
         ha='center', fontsize=10.5, color='#374151')
chk(fig); fig.savefig('s1_kernels.png'); plt.close(fig)

# s1_shift:原图 / 右移 4 / 两者各自的竖边特征图
def sh(t, k):
    o = np.zeros_like(t); o[:, k:] = t[:, :-k]; return o
gs = sh(g[0, 0].numpy(), 4)
kv = torch.tensor(K['竖边核']).float()[None, None]
f0 = F.conv2d(g, kv, padding=1)[0, 0].numpy()
f1 = F.conv2d(torch.tensor(gs)[None, None], kv, padding=1)[0, 0].numpy()
v = abs(f0).max()
fig, ax = plt.subplots(1, 4, figsize=(12, 3.6))
ax[0].imshow(g[0, 0], cmap='gray'); ax[0].set_title('原图', fontsize=11)
ax[1].imshow(gs, cmap='gray'); ax[1].set_title('右移 4 像素', fontsize=11)
ax[2].imshow(f0, cmap='bwr', vmin=-v, vmax=v); ax[2].set_title('原图的竖边图', fontsize=11)
ax[3].imshow(f1, cmap='bwr', vmin=-v, vmax=v); ax[3].set_title('右移后的竖边图', fontsize=11)
for a in ax:
    a.set_xticks([0, 8, 16, 24, 31]); a.set_yticks([]); a.grid(axis='x', color=GREEN, lw=0.8)
    a.tick_params(labelsize=10.5)
chk(fig); fig.savefig('s1_shift.png'); plt.close(fig)
