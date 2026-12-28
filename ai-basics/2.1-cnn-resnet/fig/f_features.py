"""画 s1_features(第一节 1.7),读 ../feats.npz(s1_resnet18.py 生成)和 ../cats.npy。"""
import sys; sys.path.insert(0, '.')
from base import *
from chk import chk
d = np.load('../feats.npz')
img = np.load('../cats.npy')[0]

# 左:conv1 的 64 个 7×7 核(每个核 3 通道当 RGB 显示);右:各层 4 个通道的特征图
w = d['w1']                                   # 64×3×7×7
fig = plt.figure(figsize=(13, 6.6))
gs = fig.add_gridspec(5, 9, width_ratios=[1] * 4 + [1.1] + [1] * 4, hspace=0.35, wspace=0.1)
axw = fig.add_subplot(gs[:, :4])
grid = np.ones((8 * 8 + 1, 8 * 8 + 1, 3))
for i in range(64):
    k = w[i].transpose(1, 2, 0)
    k = (k - k.min()) / (k.max() - k.min())
    r, c = divmod(i, 8)
    grid[r * 8 + 1:r * 8 + 8, c * 8 + 1:c * 8 + 8] = k
axw.imshow(grid, interpolation='nearest'); axw.axis('off')
axw.set_title('第 1 层的 64 个 7×7 核(训练学出来的)', fontsize=11)
rows = [('conv1', '第1层 112×112'), ('layer1', 'layer1 56×56'),
        ('layer2', 'layer2 28×28'), ('layer3', 'layer3 14×14'), ('layer4', 'layer4 7×7')]
for r, (k, lab) in enumerate(rows):
    for c in range(4):
        a = fig.add_subplot(gs[r, 5 + c])
        a.imshow(d[k][c], cmap='viridis', interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        if c == 0: a.set_ylabel(lab, fontsize=10.5, rotation=0, ha='right', va='center')
fig.text(0.72, 0.93, '同一张猫图在各层的特征图(每层挑 4 个通道)', ha='center', fontsize=11)
chk(fig); fig.savefig('s1_features.png'); plt.close(fig)
