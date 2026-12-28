# 对应文章:第三节 3.2 小节 GRPO 流程图和优势手算表。
# 来源:写文章时的原始脚本,原样(图的输出路径 fig/b_grpo.png)。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python b_grpo.py
# 输入:无,只用 numpy、matplotlib。
import sys; sys.path.insert(0,'fig')
from base import *
fig, ax = plt.subplots(figsize=(12, 3.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis('off')
items = [('1 一道题\n(17+25=?)', BLUE), ('2 采样 G 个回答\n(同一模型, 温度>0)', BLUE),
         ('3 规则打分\n对 1 / 错 0', GREEN), ('4 组内标准化\nA=(r−均值)/标准差', ORG), ('5 更新\n对者概率升, 错者降', RED)]
w = 2.05; xs = [0.1 + i * 2.4 for i in range(5)]
for x, (t, c) in zip(xs, items): box(ax, x, 1.0, w, 1.3, t, c, fs=10.5)
for i in range(4): arr(ax, xs[i] + w + 0.03, 1.65, xs[i + 1] - 0.03, 1.65)
ax.text(6.0, 0.45, '没有价值模型, 没有奖励模型: 基线来自这一组自己的奖励', ha='center', fontsize=11, color='#374151')
from chk import chk; chk(fig); plt.savefig('fig/b_grpo.png')
import numpy as np
for r in ([1,0,0,1],[1,1,1,1],[0,0,0,1]):
    r=np.array(r,float); s=r.std(); print(r, r.mean(), round(s,3), np.round((r-r.mean())/s,3) if s>0 else 'all 0')
