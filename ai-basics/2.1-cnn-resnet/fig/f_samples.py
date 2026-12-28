# 画 s2_samples:CIFAR-10 每类前 8 张训练图
from base import *; from chk import chk
d = np.load('../data/train.npz'); X, Y = d['x'], d['y']
C = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']
fig, axs = plt.subplots(10, 9, figsize=(7.2, 7.4),
                        gridspec_kw=dict(width_ratios=[1.6]+[1]*8))
for c in range(10):
    idx = np.where(Y == c)[0][:8]
    axs[c, 0].axis('off')
    axs[c, 0].text(0.95, 0.5, f'{c} {C[c]}', ha='right', va='center', fontsize=12)
    for k, i in enumerate(idx):
        a = axs[c, k+1]; a.imshow(X[i], interpolation='nearest'); a.axis('off')
fig.suptitle('CIFAR-10:10 类,每类 8 张训练图(每张 32×32 像素)', fontsize=12.5, y=0.93)
plt.subplots_adjust(wspace=0.06, hspace=0.08)
chk(fig); fig.savefig('s2_samples.png')
