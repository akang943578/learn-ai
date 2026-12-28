# 画 s2_curve:CNN、MLP-小、MLP-大 的损失和测试准确率曲线
import sys, json; from base import *; from chk import chk
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '../cnn_result.json'))
M = [('cnn', 'CNN(14.1 万参数)', BLUE), ('mlp_same', 'MLP-小(14.1 万)', ORG),
     ('mlp_big', 'MLP-大(421 万)', GRAY)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
for k, lab, c in M:
    h = np.array(r[k]['hist'])
    a1.plot(h[:, 0], h[:, 1], color=c, lw=2, label=lab + ' 训练')
    a1.plot(h[:, 0], h[:, 3], color=c, lw=2, ls='--', label=lab + ' 测试')
    a2.plot(h[:, 0], h[:, 4] * 100, color=c, lw=2.2, label=lab)
    a2.text(h[-1, 0] + r['epochs'] * 0.03, h[-1, 4] * 100, f'{h[-1,4]*100:.1f}%', color=c,
            fontsize=11, va='center')
a1.set_title('交叉熵损失(实线训练集,虚线测试集)', fontsize=12)
a2.set_title('测试集准确率', fontsize=12)
for a in (a1, a2):
    clean(a); a.set_xlabel('轮(epoch)', fontsize=11); a.tick_params(labelsize=10.5)
    a.grid(True, color='#e5e7eb', lw=0.7)
    a.set_xticks(range(1, r['epochs'] + 1, max(1, r['epochs'] // 5)))
a2.set_ylabel('%', fontsize=11); a2.set_xlim(0.8, r['epochs'] * 1.18 + 0.2)
a1.legend(fontsize=9.5 if False else 10.5, ncol=1, frameon=False, loc='upper right')
a2.legend(fontsize=10.5, frameon=False, loc='lower right', bbox_to_anchor=(0.88, 0.02))
fig.suptitle('缩小版:训练集前 1 万张、3 轮、云服务器 CPU', fontsize=12, color='#374151')
plt.tight_layout(); chk(fig); fig.savefig('s2_curve.png')
