# 对应文章:3.2 小节,图 a_loop(Agent 循环:想 → 做 → 看)。
# 来源:写文章时的原始脚本。
# 运行:在 fig 目录下 python a_loop.py。
# 输入:无。
from base import *
from chk import chk
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 11.1); ax.set_ylim(0, 6.2); ax.axis("off")
box(ax, 0.2, 2.6, 2.2, 1.0, "用户的问题", GRAY, fs=12)
box(ax, 3.4, 4.4, 2.6, 1.1, "想:模型写下一步\n(调哪个工具、参数)", BLUE, fs=11.5)
box(ax, 7.6, 2.6, 2.6, 1.1, "做:程序执行工具\n(查手册 / 计算器)", ORG, fs=11.5)
box(ax, 3.4, 0.6, 2.6, 1.1, "看:结果追加进\n消息列表", GREEN, fs=11.5)
arr(ax, 2.4, 3.3, 3.4, 4.7)
arr(ax, 6.0, 5.0, 7.9, 3.75, BLUE)
arr(ax, 7.9, 2.55, 6.0, 1.2, ORG)
arr(ax, 4.7, 1.75, 4.7, 4.35, GREEN)
ax.text(4.85, 3.05, "再想", fontsize=11.5, color=GREEN)
ax.text(7.25, 4.55, "写出 <tool_call>", fontsize=11, color=BLUE)
ax.text(7.2, 1.6, "返回文字", fontsize=11, color=ORG)
box(ax, 8.0, 4.75, 2.9, 1.0, "完成:不再调工具,\n直接写答案", PUR, fs=11.5)
ax.annotate("", xy=(8.0, 5.4), xytext=(6.0, 5.4),
            arrowprops=dict(arrowstyle="-|>", color=PUR, lw=1.8, ls="--"))
ax.text(6.2, 5.6, "没有 <tool_call>", fontsize=11, color=PUR)
ax.text(0.2, 0.2, "最多转 N 圈(本节 N=6),到上限还没完成就停", fontsize=11, color="#374151")
ax.set_title("Agent 循环:想 → 做 → 看 → 再想,直到模型不再调用工具", fontsize=13.5)
chk(fig); fig.savefig("a_loop.png", dpi=110, bbox_inches="tight"); plt.close()
