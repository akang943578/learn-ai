# 画 s2_errors:左边混淆矩阵,右边最自信的 12 张错图
import sys, json; from base import *; from chk import chk
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '../cnn_result.json'))
C = r['classes']; cm = np.array(r['cm'])
fig = plt.figure(figsize=(12, 5.4))
a = fig.add_axes([0.04, 0.08, 0.42, 0.82])
a.imshow(cm, cmap='Blues')
for i in range(10):
    for j in range(10):
        a.text(j, i, cm[i, j], ha='center', va='center', fontsize=10.5,
               color='white' if cm[i, j] > cm.max() * 0.5 else '#111827')
a.set_xticks(range(10)); a.set_xticklabels(C, fontsize=10.5)
a.set_yticks(range(10)); a.set_yticklabels(C, fontsize=10.5)
a.set_xlabel('模型预测', fontsize=11); a.set_ylabel('真实类别', fontsize=11)
a.set_title('混淆矩阵(测试集 1 万张,每行 1,000 张)', fontsize=12)
E = r['errors'][:12]
for k, e in enumerate(E):
    ax = fig.add_axes([0.52 + (k % 4) * 0.12, 0.62 - (k // 4) * 0.29, 0.1, 0.2])
    ax.imshow(np.array(e['img'], dtype=np.uint8), interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"真:{C[e['true']]}\n判:{C[e['pred']]} {e['p']:.2f}",
                 fontsize=10.5, color=RED)
fig.text(0.75, 0.97, '最自信的 12 个错误(数字是模型给错误类别的概率)',
         ha='center', fontsize=12)
chk(fig); fig.savefig('s2_errors.png')
