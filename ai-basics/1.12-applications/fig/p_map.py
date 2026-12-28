# 对应文章:开头的全篇路线图 p_map(模型的三个毛病 → 对应补法 → 评测)。
# 来源:写文章时的原始脚本。
# 运行:python fig/p_map.py。
# 输入:无。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

probs = [
    ("不知道私有资料和新资料", "例:「青禾科技年假几天?」\n它没见过手册,只能编"),
    ("不会精确计算,不能查、不能动手", "例:37×489 算错,\n不知道今天几号"),
    ("多步任务只能一口气答完", "例:出差 3 天能报多少钱?\n要先查手册再计算"),
]
fixes = [
    ("RAG:先查资料再回答", "第一节", BLUE),
    ("工具调用:写出要调用什么,\n程序替它执行", "第二节", PUR),
    ("Agent:想 → 做 → 看结果,\n循环到完成", "第三节", ORG),
]
fig, ax = plt.subplots(figsize=(12.7, 6.6))
ax.set_xlim(0, 12.7); ax.set_ylim(0, 6.6); ax.axis('off')
ax.text(2.0, 6.3, "训练好的模型的毛病", ha='center', fontsize=13, weight='bold', color='#374151')
ax.text(6.4, 6.3, "本篇的补法", ha='center', fontsize=13, weight='bold', color='#374151')
ax.text(10.75, 6.3, "补得好不好", ha='center', fontsize=13, weight='bold', color='#374151')
H = 1.5
ys = [4.4, 2.5, 0.6]
for (t, ex), (f, sec, c), y in zip(probs, fixes, ys):
    box(ax, 0.1, y, 3.8, H, "", RED)
    ax.text(2.0, y + H - 0.38, t, ha='center', va='center', fontsize=11.5, weight='bold', color=RED)
    ax.text(2.0, y + 0.5, ex, ha='center', va='center', fontsize=10.5, color='#374151')
    box(ax, 4.6, y, 3.6, H, "", c)
    ax.text(6.4, y + H - 0.48, f, ha='center', va='center', fontsize=11.5, color='#111827')
    ax.text(6.4, y + 0.28, sec, ha='center', va='center', fontsize=11, weight='bold', color=c)
    arr(ax, 3.95, y + H / 2, 4.55, y + H / 2)
    arr(ax, 8.25, y + H / 2, 9.05, 3.3 + (y - 2.5) * 0.35)
box(ax, 9.1, 1.6, 3.3, 3.4, "", GREEN)
ax.text(10.75, 4.45, "评测", ha='center', va='center', fontsize=13, weight='bold', color=GREEN)
ax.text(10.75, 3.25, "带标准答案的题集\n+ 打分规则\n→ 准确率", ha='center', va='center', fontsize=11, color='#111827')
ax.text(10.75, 2.0, "第四节", ha='center', va='center', fontsize=11, weight='bold', color=GREEN)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
