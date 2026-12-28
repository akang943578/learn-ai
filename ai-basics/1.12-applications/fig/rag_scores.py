# 对应文章:1.7 小节,图 rag_scores(同一个问题换一个词,25 块的相似度)。
# 来源:写文章时的原始脚本;数据来自 ../scores_cpu.json(scores_cpu.py 的输出)。
# 运行:python rag_scores.py(在 fig 目录下)。
# 输入:../scores_cpu.json。
from base import *
from chk import chk
import json
d = json.load(open('../scores_cpu.json', encoding='utf-8'))
qa, qb = "我想在家上班,需要满足什么条件?", "我想远程办公,需要满足什么条件?"
x = np.arange(25); lab = [f"H{i+1:02d}" for i in x]
fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
titles = ['问「在家上班」:正确条目 H02(绿)只排第 4,被挤出前 3;红色是排进前 3 的其他条目',
          '问「远程办公」:正确条目 H02(绿)排第 1;红色是第 2、3 名']
for ax, q, name in [(axs[0], qa, titles[0]), (axs[1], qb, titles[1])]:
    s = np.array(d[q]); top = np.argsort(-s)[:3]
    c = [RED if i in top and i != 1 else (GREEN if i == 1 else GRAY) for i in x]
    ax.bar(x, s, color=c, width=0.7)
    ax.set_ylim(0.2, 0.75); clean(ax); ax.set_ylabel('余弦相似度', fontsize=11)
    ax.set_title(name, fontsize=11.5, loc='left')
    ax.text(1, s[1] + 0.012, f'{s[1]:.3f}', ha='center', va='bottom', rotation=90, fontsize=10.5, color=GREEN)
    for i in top:
        if i != 1: ax.text(i, s[i] + 0.012, f'{s[i]:.3f}', ha='center', va='bottom', rotation=90, fontsize=10.5, color=RED)
    ax.tick_params(labelsize=10.5)
axs[1].set_xticks(x); axs[1].set_xticklabels(lab, rotation=90, fontsize=10.5)
fig.tight_layout(); chk(fig); fig.savefig('rag_scores.png')
