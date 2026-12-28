# 对应文章:第四节 4.4 小节的图 c_rl_curve(左:测试准确率,中:采样平均奖励,右:全错组占比)。
# 来源:写文章时的原始画图脚本,原样。
# 运行:先跑 arith_sft.py 和 arith_rl.py,再 cd fig; python c_plot.py
# 输入:../rl_result.json。
import json, numpy as np
from base import *
from chk import chk
r = json.load(open("../rl_result.json"))
def ser(k, key):
    L = [x for x in r[k]["log"] if key in x]
    return [x["step"] for x in L], [x[key] for x in L]
def sm(y, w=10): return np.convolve(y, np.ones(w)/w, mode="valid")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for k, lab in [("rl","RL(无 KL)"),("rl_kl","RL(KL 0.05)"),("sft","继续 SFT")]:
    s, y = ser(k, "acc"); ax[0].plot(s, y, marker="o", label=lab)
ax[0].set_title("测试准确率(500 道新题,贪心)"); ax[0].set_xlabel("训练步(每步 32 道新题)"); ax[0].legend(loc="lower right")
s, y = ser("rl", "reward"); ax[1].plot(s[9:], sm(y), label="平均奖励(滑动10步)")
ax[1].set_title("RL 训练中的平均奖励(温度 1.0 采样)"); ax[1].set_xlabel("训练步"); ax[1].legend(loc="lower right")
for key, lab in [("all1","全对组比例"),("all0","全错组比例")]:
    s, y = ser("rl", key); ax[2].plot(s[9:], sm(y), label=lab+"(滑动10步)")
ax[2].set_title("每组 8 个回答:全对 / 全错的题占比"); ax[2].set_xlabel("训练步"); ax[2].set_ylim(0,0.34); ax[2].legend(loc="upper right")
plt.tight_layout(); plt.savefig("c_rl_curve.png", dpi=130)
chk(fig)
