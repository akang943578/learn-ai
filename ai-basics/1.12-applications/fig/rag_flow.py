# 对应文章:1.2 小节,图 rag_flow(RAG 五步示意,文字是示意,分数见 1.4 实测)。
# 来源:写文章时的原始脚本。
# 运行:python rag_flow.py(在 fig 目录下)。
# 输入:无。
from base import *
from chk import chk
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis('off')
ax.text(0.1, 3.95, '提前做一次(建索引)', fontsize=12, color=BLUE, weight='bold')
box(ax, 0.1, 2.6, 2.2, 1.0, '员工手册\n25 条', BLUE)
box(ax, 3.0, 2.6, 2.4, 1.0, '① 切块\n每条一块', BLUE)
box(ax, 6.1, 2.6, 3.7, 1.0, '② 每块变成向量\n25 个 512 维向量', BLUE)
arr(ax, 2.3, 3.1, 3.0, 3.1, BLUE); arr(ax, 5.4, 3.1, 6.1, 3.1, BLUE)
ax.text(0.1, 1.85, '每次提问都做', fontsize=12, color=ORG, weight='bold')
box(ax, 0.1, 0.3, 2.2, 1.2, '问题:\n入职 4 年\n年假几天?', ORG)
box(ax, 3.0, 0.3, 2.4, 1.2, '③ 问题也变向量\n和 25 块比相似度\n取最像的 3 块', ORG)
box(ax, 6.1, 0.3, 1.7, 1.2, '④ 拼进\n提示词', ORG)
box(ax, 8.4, 0.3, 1.4, 1.2, '⑤ 模型\n照着答', GREEN)
arr(ax, 2.3, 0.9, 3.0, 0.9, ORG); arr(ax, 5.4, 0.9, 6.1, 0.9, ORG)
arr(ax, 7.8, 0.9, 8.4, 0.9, ORG)
arr(ax, 7.0, 2.6, 4.6, 1.5, GRAY)
chk(fig); fig.savefig('rag_flow.png')
