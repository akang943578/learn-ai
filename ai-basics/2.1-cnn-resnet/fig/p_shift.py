"""开场图 p_shift:原图、右移 4 像素、两者逐像素差。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
a = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cats.npy'))[0]
b = np.zeros_like(a); b[:, 4:] = a[:, :-4]
d = np.abs(a.astype(int) - b.astype(int)).mean(axis=2)
fig, axs = plt.subplots(1, 3, figsize=(11, 4.2))
for ax, im, t in zip(axs, [a, b, d], ["原图(32×32)", "整体右移 4 像素", "两张图逐像素的差"]):
    if im.ndim == 3: ax.imshow(im, interpolation='nearest')
    else:
        h = ax.imshow(im, cmap='magma', vmin=0, vmax=255, interpolation='nearest')
    ax.set_title(t, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
cb = fig.colorbar(h, ax=axs[2], fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=10.5)
cb.set_label("差的大小(0~255)", fontsize=10.5)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_shift.png'))
