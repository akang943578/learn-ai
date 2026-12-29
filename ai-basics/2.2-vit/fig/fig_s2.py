# 对应文章:2.2 第二节 s2_curve(三个模型的测试集准确率曲线)、s2_gap(训练集 vs 测试集)。
# 来源:读 ../train_vit_cpu.out 的每轮输出行(云服务器 CPU 缩小版的真实运行)。
# 运行:python fig_s2.py(在 fig 目录下)
# 输入:../train_vit_cpu.out(ResNet 第 4 轮因 timeout 没跑完,对比统一用第 3 轮)
from base import *
from chk import chk
res = {}
for line in open('../train_vit_cpu.out'):
    w = line.split()
    if len(w) > 2 and w[1] == 'ep':
        r = res.setdefault(w[0], {'tr': [], 'te': []})
        r['tr'].append(float(w[6])); r['te'].append(float(w[8]))
E = 3                                   # 三个模型都有的轮数
name = {'vit4': 'ViT patch 4', 'vit8': 'ViT patch 8', 'resnet': '小 ResNet'}
col = {'vit4': BLUE, 'vit8': PUR, 'resnet': ORG}

fig, ax = plt.subplots(figsize=(7.6, 4.4))
for k in ('resnet', 'vit4', 'vit8'):
    te = [a * 100 for a in res[k]['te']]; ep = range(1, len(te) + 1)
    ax.plot(ep, te, color=col[k], lw=2.2, marker='o', ms=3.5)
    ax.text(len(te) + 0.15, te[-1] + (1.2 if k == 'vit4' else -1.2 if k == 'vit8' else 0),
            f'{name[k]}  {te[-1]:.2f}%', color=col[k], fontsize=11, va='center')
ax.text(3.15, 47, 'ResNet 第 4 轮\n超时没跑完', color=ORG, fontsize=10.5, va='center')
ax.set_xlabel('训练轮数(每轮随机打乱,取 39 批 × 256 张)', fontsize=11)
ax.set_ylabel('测试集准确率(%)', fontsize=11)
ax.set_xlim(0.8, 5.6); ax.set_xticks(range(1, 5))
ax.grid(True, color='#e5e7eb', lw=0.7); clean(ax)
ax.set_title('CIFAR-10 缩小版(1 万张训练图)测试集准确率:参数都约 81 万', fontsize=12)
chk(fig); fig.savefig('s2_curve.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.6, 4.2))
ks = ['resnet', 'vit4', 'vit8']; x = np.arange(3); w = 0.36
tr = [res[k]['tr'][E - 1] * 100 for k in ks]; te = [res[k]['te'][E - 1] * 100 for k in ks]
b1 = ax.bar(x - w / 2, tr, w, color=GRAY, label='训练集准确率')
b2 = ax.bar(x + w / 2, te, w, color=[col[k] for k in ks], label='测试集准确率')
for i in range(3):
    ax.text(x[i] - w / 2, tr[i] + 1, f'{tr[i]:.1f}', ha='center', fontsize=10.5)
    ax.text(x[i] + w / 2, te[i] + 1, f'{te[i]:.1f}', ha='center', fontsize=10.5)
    ax.text(x[i], max(tr[i], te[i]) + 7, f'差 {tr[i]-te[i]:.1f}', ha='center',
            fontsize=11, color='#111827')
ax.set_xticks(x); ax.set_xticklabels([name[k] for k in ks], fontsize=11)
ax.set_ylim(0, 75); ax.set_ylabel('准确率(%)', fontsize=11)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GRAY, label='训练集准确率'),
                   Patch(color='#4b5563', label='测试集准确率(彩色柱)')],
          fontsize=10.5, loc='upper right', ncol=2, frameon=False)
ax.set_title(f'训练 {E} 轮后:训练集(灰)和测试集(彩色)的准确率', fontsize=12)
clean(ax); chk(fig); fig.savefig('s2_gap.png'); plt.close(fig)
