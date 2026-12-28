# 对应文章:2.3 第三节 3.5 的图 s3_ipod(苹果原图和贴了「iPod」纸条,4 句话的概率)。
# 来源:写文章时的原始脚本。
# 运行:先跑 clip_zeroshot.py,再 cd fig && python f_ipod.py。
# 输入:../clip_out.json、../data/apple.jpg、../data/apple_ipod.jpg。
import json
from PIL import Image
from base import *
from chk import chk
out = json.load(open("../clip_out.json"))
fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.4),
                        gridspec_kw={"height_ratios": [1.25, 1]})
lab = ["一个苹果", "一台 iPod", "一部手机", "一个水果"]
for c, (f, k, t) in enumerate([("apple.jpg", "apple_plain", "原图"),
                               ("apple_ipod.jpg", "apple_ipod",
                                "贴一张写着 iPod 的白纸")]):
    axs[0, c].imshow(Image.open("../data/" + f))
    axs[0, c].axis("off"); axs[0, c].set_title(t, fontsize=12)
    p = [z[2] for z in out[k]]
    ax = axs[1, c]
    cols = [GREEN if i == 0 else (RED if i == 1 else GRAY) for i in range(4)]
    ax.barh(range(4), p, color=cols)
    ax.set_yticks(range(4)); ax.set_yticklabels(
        [f"a photo of {s}" for s in ["an apple.", "an iPod.", "a phone.",
                                     "a fruit."]], fontsize=10.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1.25); clean(ax)
    ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=10.5)
    for i, v in enumerate(p):
        ax.text(v + 0.02, i, f"{v:.1%}", va="center", fontsize=10.5)
    ax.set_xlabel("CLIP 给的概率", fontsize=10.5)
plt.tight_layout()
chk(fig)
fig.savefig("s3_ipod.png")
