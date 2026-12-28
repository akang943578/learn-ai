# 对应文章:第四节 4.5 小节的图 w4_curve(左:测试准确率;中、右:RL 每步采样里写步骤的比例和平均长度)。
# 来源:写文章时的原始画图脚本,原样。
# 运行:先跑 cot_rl.py,再 cd fig; python w4_plot.py
# 输入:../cot_result.json。
import json
from base import *
from chk import chk
r = json.load(open("../cot_result.json"))
def ev(k, mode, key):
    L = [x for x in r[k][mode]["log"] if key in x]
    return [x["step"] for x in L], [x[key] for x in L]
def tr(k, key):
    L = [x for x in r[k]["rl"]["log"] if x.get("train")]
    return [x["step"] for x in L], [x["train"][key] for x in L]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for k, mode, lab, c, ls in [("A", "rl", "RL,设置 A", BLUE, "-"),
        ("A", "sft", "继续 SFT,设置 A", GRAY, "--"), ("B", "rl", "RL,设置 B", ORG, "-")]:
    s, y = ev(k, mode, "self"); ax[0].plot(s, y, color=c, ls=ls, marker="o", ms=3, label=lab)
ax[0].set_title("测试准确率(500 道新题,贪心)", fontsize=12)
for i, key, t in [(1, "ratio", "训练采样里先写步骤的比例"), (2, "len", "训练采样的平均回答长度(字符)")]:
    for k, lab, c in [("A", "RL,设置 A", BLUE), ("B", "RL,设置 B", ORG)]:
        s, y = tr(k, key); ax[i].plot(s, y, color=c, lw=1.6, label=lab)
    ax[i].set_title(t, fontsize=12)
for a_ in ax:
    a_.set_xlabel("RL 步数(每步 32 道新题)", fontsize=11); a_.tick_params(labelsize=10.5); clean(a_)
ax[0].set_ylim(0, 1.02); ax[1].set_ylim(-0.02, 1.05); ax[2].set_ylim(0, 30)
ax[0].legend(loc="lower right", fontsize=10.5); ax[1].legend(loc="center right", fontsize=10.5)
ax[2].legend(loc="center right", fontsize=10.5)
plt.tight_layout(); plt.savefig("w4_curve.png", dpi=130)
chk(fig)
