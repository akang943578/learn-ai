# 对应文章:4.5 小节的图 lim(Lost in the Middle 的 U 形曲线)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python lim.py
# 输入:无,数字抄自论文附录表 6。
from base import *
from chk import chk
# Liu 等 2023 表 6:20 篇文档,GPT-3.5-Turbo,答案所在文档的位置 vs 准确率
pos = [1, 5, 10, 15, 20]
acc = [75.8, 57.2, 53.8, 55.4, 63.2]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(pos, acc, 'o-', color=RED, lw=2.4, label='把 20 篇文档都给它')
ax.axhline(56.1, color=GRAY, ls='--', lw=1.8, label='一篇都不给(闭卷)56.1%')
for x, y in zip(pos, acc):
    ax.annotate(f'{y}%', (x, y), textcoords='offset points', xytext=(0, 9 if x != 10 else -20), ha='center', fontsize=11)
ax.set_xticks(pos); ax.set_xticklabels(['第1篇', '第5篇', '第10篇', '第15篇', '第20篇'])
ax.set_xlabel('含答案的那篇文档排在第几'); ax.set_ylabel('答对率 %')
ax.set_ylim(45, 82); ax.legend(fontsize=10.5, loc='upper center', frameon=False)
ax.set_title('GPT-3.5-Turbo 多文档问答(Liu 等 2023 表 6)', fontsize=12)
clean(ax); plt.tight_layout(); plt.savefig('lim.png'); chk(fig)
