# 对应文章:4.4 小节(图 e_acc:三种系统在四种打分方式下的准确率)。
# 来源:写文章时的原始脚本。
# 运行:python fig/e_plot.py,几秒;只画图,不加载模型。
# 输入:eval_min.json(上一级目录);输出 fig/e_acc.png。
import os, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
here = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(here, "..", "eval_min.json"), encoding="utf-8"))["summary"]
systems = [("none", "不查资料"), ("top1", "RAG 取 1 条"), ("top3", "RAG 取 3 条")]
rules = [("em", "精确匹配", GRAY), ("kw", "包含关键数字", BLUE),
         ("j15", "裁判 1.5B", ORG), ("j3", "裁判 3B", PUR)]
fig, ax = plt.subplots(figsize=(9, 4.6))
w = 0.2
for j, (k, lab, c) in enumerate(rules):
    for i, (s, _) in enumerate(systems):
        n = S[s]["n"]; v = S[s][k]
        x = i + (j - 1.5) * w
        ax.bar(x, v / n * 100, w * 0.92, color=c, label=lab if i == 0 else None)
        ax.text(x, v / n * 100 + 1.5, str(v), ha="center", fontsize=10.5)
ax.set_xticks(range(3)); ax.set_xticklabels([t for _, t in systems], fontsize=12)
ax.set_ylabel("答对比例(%)", fontsize=11); ax.set_ylim(0, 115)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(fontsize=10.5, ncol=4, loc="upper left", frameon=False)
ax.set_title(f"同一份 {S['none']['n']} 道题,柱顶数字是答对题数", fontsize=12)
clean(ax)
chk(fig)
fig.savefig(os.path.join(here, "e_acc.png"))
print("saved")
