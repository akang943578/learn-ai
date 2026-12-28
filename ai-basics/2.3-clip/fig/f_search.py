# 对应文章:2.3 第三节 3.4 的图 s3_search(4 句英文查询在 1000 张里最像的 4 张)。
# 来源:写文章时的原始脚本。
# 运行:先跑 clip_zeroshot.py,再 cd fig && python f_search.py。
# 输入:../clip_out.json、../search.npz。
import json, numpy as np
from base import *
from chk import chk
out = json.load(open("../clip_out.json"))
X = np.load("../search.npz")["X"]
zh = {"a photo of a red car.": "一辆红色的车",
      "a photo of a ship at sea.": "海上的船",
      "a photo of a horse running on grass.": "草地上奔跑的马",
      "a photo of an animal in the snow.": "雪地里的动物"}
Q = list(out["search"])
fig, axs = plt.subplots(len(Q), 4, figsize=(7.2, 10.0))
for r, q in enumerate(Q):
    for c in range(4):
        ax = axs[r, c]
        ax.imshow(X[r * 4 + c], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        i, lab, s = out["search"][q][c]
        ax.set_xlabel(f"{lab}  {s:.3f}", fontsize=10.5)
    # 行标题:真实的英文查询原文,括号里是中文意思
    axs[r, 0].set_title(f"{q}({zh[q]})", fontsize=11, loc="left", x=0.0)
fig.suptitle("以文搜图:每行上方是实际输入的英文查询,取 1000 张里余弦最高的 4 张\n"
             "图下:CIFAR-10 原标签和余弦相似度", fontsize=11.5)
plt.tight_layout()
fig.savefig("s3_search.png")
chk(fig)
