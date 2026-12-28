# 对应文章:3.3 小节(图 m3_speed,四种前馈层的耗时)。
# 来源:写文章时的原始画图脚本。
# 运行:在 fig 目录下 python m3_speed.py。
# 输入:../colab_bench.out(m3_bench.py 在 T4 上的输出)。几秒。
from base import *
from chk import chk
rows = []
for line in open('../colab_bench.out'):
    p = line.split()
    if len(p) == 7 and p[0].isdigit():
        rows.append([float(v) for v in p[:5]])
r = np.array(rows); d = r[:, 0]
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for j, l, c, m in ((1, '小稠密(中间 4d)', GRAY, 'o'), (2, 'MoE 朴素循环', RED, 's'),
                   (3, 'MoE 批量矩阵乘', ORG, '^'), (4, '大稠密(中间 32d,总参数同 MoE)', BLUE, 'D')):
    ax.plot(d, r[:, j], '-' + m, color=c, label=l, ms=5)
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(d); ax.set_xticklabels([str(int(v)) for v in d], fontsize=10.5)
ax.set_xlabel('向量宽度 d', fontsize=11); ax.set_ylabel('一次前向耗时(毫秒,对数刻度)', fontsize=11)
ax.set_title('T4,16384 个 token,float16,只测前馈层', fontsize=11)
ax.legend(fontsize=10.5, loc='upper left'); clean(ax)
fig.savefig('m3_speed.png'); chk(fig)
