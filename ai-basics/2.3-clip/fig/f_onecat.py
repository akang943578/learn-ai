# 对应文章:2.3 第三节的图 s3_onecat(CIFAR-10 第 0 张猫的 10 个概率)、s3_panda(熊猫:只给 10 句和加 3 句新描述)。
# 来源:写文章时的原始脚本。
# 运行:先跑 clip_zeroshot.py,再 cd fig && python f_onecat.py。
# 输入:../clip_out.json、../data/cifar-10-batches-py/test_batch、../data/panda.jpg。
import json, pickle, numpy as np
from PIL import Image
from base import *
from chk import chk
out = json.load(open("../clip_out.json"))
d = pickle.load(open("../data/cifar-10-batches-py/test_batch", "rb"),
                encoding="bytes")
img = d[b"data"][out["one_idx"]].reshape(3, 32, 32).transpose(1, 2, 0)

fig, (a0, a1) = plt.subplots(1, 2, figsize=(8.4, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.9]})
a0.imshow(img, interpolation="nearest"); a0.axis("off")
a0.set_title("CIFAR-10 测试集第 0 张\n(32×32,标签 cat)", fontsize=11)
cs = list(out["one"]); p = [out["one"][c][1] for c in cs]
a1.barh(range(10), p, color=[GREEN if c == "cat" else
                             (ORG if c == "dog" else GRAY) for c in cs])
a1.set_yticks(range(10))
a1.set_yticklabels([f"a photo of a {c}." for c in cs], fontsize=10.5)
a1.invert_yaxis(); a1.set_xlim(0, 0.6); clean(a1)
a1.tick_params(axis="x", labelsize=10.5)
for i, v in enumerate(p):
    a1.text(v + 0.008, i, f"{v:.1%}", va="center", fontsize=10.5)
a1.set_xlabel("概率(余弦 ×100 后做 softmax)", fontsize=10.5)
plt.tight_layout(); chk(fig); fig.savefig("s3_onecat.png"); plt.close()

fig = plt.figure(figsize=(9.4, 3.9))
a0 = fig.add_axes([0.0, 0.1, 0.3, 0.8])
a0.imshow(Image.open("../data/panda.jpg")); a0.axis("off")
a0.set_title("一张熊猫照片", fontsize=11)
for k, (key, t, x) in enumerate([("panda_only10", "只给 CIFAR-10 的 10 句", 0.47),
                                 ("panda", "10 句 + 3 句新描述", 0.82)]):
    ax = fig.add_axes([x, 0.15, 0.16, 0.7])
    r = sorted(out[key], key=lambda z: -z[2])[:3]
    ax.barh(range(3), [z[2] for z in r],
            color=[GREEN if "panda" in z[0] else ORG for z in r])
    ax.set_yticks(range(3))
    ax.set_yticklabels([z[0][len("a photo of a "):].rstrip(".") for z in r],
                       fontsize=10.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1.45); clean(ax)
    ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=10.5)
    for i, z in enumerate(r):
        ax.text(z[2] + 0.03, i, (f"{z[2]:.2%}" if z[2] > 0.99 else f"{z[2]:.1%}"), va="center", fontsize=10.5)
    ax.set_title(t + "\n(概率最高的 3 句)", fontsize=10.5)
chk(fig); fig.savefig("s3_panda.png"); plt.close()
