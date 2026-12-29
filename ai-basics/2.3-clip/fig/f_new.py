# 对应文章:2.3 的图 s1_proj(1.3 手算的投影和余弦)、s2_pairs(2.1 一个 batch)、
#   s2_loss(2.2 每行、每列的 softmax 和负梯度)、s2_temp(2.3 温度)、
#   s2_toy(2.4 玩具数据流)、s3_flow(3.1 零样本分类流程)。
# 来源:改稿补图时写的脚本,只用 numpy、torch CPU,几秒跑完。
# 运行:cd fig && python f_new.py。
# 输入:手设数字(和 hand2.py、grad.py、hand.py、bound.py 相同);s3_flow 的余弦和概率读 ../clip_zeroshot.out。
from base import *
from chk import chk
import re, os, torch

# ---------- s1_proj:1.3 手算,投影后除以长度,看夹角 ----------
X = np.array([1, 2, 0.]); Wimg = np.array([[1, 0], [0, 1], [1, 1.]])
A = np.array([1, 1.5]); B = np.array([3, 0.]); Wtxt = np.array([[1, 0], [0, 2.]])
vi, va, vb = X @ Wimg, A @ Wtxt, B @ Wtxt
ui, ua, ub = [v / np.linalg.norm(v) for v in (vi, va, vb)]
ca, cb = ui @ ua, ui @ ub
print('proj', vi, va, vb, 'cos', round(ca, 3), round(cb, 3))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5))
ax = axs[0]; axes2d(ax, (-0.5, 3.6), (-0.5, 3.6)); ax.set_xticks(range(4)); ax.set_yticks(range(1, 4))
for v, c, t, o in [(vi, BLUE, f'照片 {tuple(vi.astype(int))}', (0.1, 0.0)),
                   (va, RED, f'句子 A {tuple(va.astype(int))}', (0.1, 0.0)),
                   (vb, GREEN, f'句子 B {tuple(vb.astype(int))}', (-0.4, 0.2))]:
    vec(ax, v, c, t, off=o, fs=11)
ax.set_title('投影后:长度各不相同', fontsize=11.5)
ax = axs[1]; axes2d(ax, (-0.3, 1.45), (-0.3, 1.48)); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0.5, 1])
th = np.linspace(0, np.pi / 2, 100); ax.plot(np.cos(th), np.sin(th), color=GRAY, lw=1, ls='--')
ax.text(0.62, 0.55, '半径 1 的圆', fontsize=10.5, color='#6b7280')
for v, c, t, o in [(ui, BLUE, '照片', (0.03, 0.03)), (ua, RED, '句子 A', (-0.28, 0.05)),
                   (ub, GREEN, '句子 B', (0.02, 0.05))]:
    vec(ax, v, c, t, off=o, fs=11)
a_i, a_a = np.degrees(np.arctan2(ui[1], ui[0])), np.degrees(np.arctan2(ua[1], ua[0]))
ax.add_patch(Arc((0, 0), 0.9, 0.9, theta1=a_i, theta2=a_a, color=RED, lw=1.8))
ax.add_patch(Arc((0, 0), 0.55, 0.55, theta1=0, theta2=a_i, color=GREEN, lw=1.8))
ax.text(-0.25, 1.33, f'照片和句子 A:夹角 {a_a - a_i:.0f}°,余弦 {ca:.3f}', fontsize=10.5, color=RED)
ax.annotate('', xy=(0.36, 0.86), xytext=(0.1, 1.3), arrowprops=dict(arrowstyle='->', color=RED))
ax.text(0.15, -0.2, f'照片和句子 B:夹角 {a_i:.0f}°,余弦 {cb:.3f}', fontsize=10.5, color=GREEN)
ax.set_title('除以长度后:都落在圆上,只比方向', fontsize=11.5)
chk(fig); fig.savefig('s1_proj.png'); plt.close(fig)

# ---------- 公共:手设 3×3 相似度表 ----------
S = torch.tensor([[0.8, 0.3, 0.1], [0.4, 0.7, 0.2], [0.1, 0.2, 0.9]])
IMG = ['图 1 猫', '图 2 狗', '图 3 汽车']; TXT = ['话 1\n「一只猫」', '话 2\n「一只狗」', '话 3\n「一辆汽车」']

def grid(ax, M, fmt, cmap, vmin, vmax, title, diag=True):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, fmt(M[i][j]), ha='center', va='center', fontsize=11.5,
                    weight='bold' if i == j else 'normal')
            if diag and i == j:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=GREEN, lw=3))
    ax.set_xticks(range(3)); ax.set_xticklabels(TXT, fontsize=10.5)
    ax.set_yticks(range(3)); ax.set_yticklabels(IMG, fontsize=10.5)
    ax.set_title(title, fontsize=11.5)

# ---------- s2_pairs:2.1 一个 batch 的 N×N 表 ----------
fig, ax = plt.subplots(figsize=(7.2, 5.2))
grid(ax, S.numpy(), lambda v: f'{v:.1f}', 'Blues', 0, 1.3, '')
ax.xaxis.tick_top(); ax.set_xlabel('3 句话各算一个向量', fontsize=11); ax.xaxis.set_label_position('top')
ax.set_ylabel('3 张图各算一个向量', fontsize=11)
for (i, j) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]:
    ax.text(j + 0.3, i + 0.33, '负例', fontsize=10.5, color='#6b7280', ha='center')
for i in range(3): ax.text(i + 0.27, i + 0.33, '配对', fontsize=10.5, color='white', ha='center', weight='bold')
ax.text(1, 2.7, '每格 = 这张图和这句话的余弦相似度(手设)\n绿框 3 格是网上原本挨在一起的图文,其余 3×3−3 = 6 格当负例',
        fontsize=10.5, ha='center', va='top')
chk(fig); fig.savefig('s2_pairs.png'); plt.close(fig)

# ---------- s2_loss:2.2 每行 softmax、每列 softmax、负梯度 ----------
s = S.clone().requires_grad_()
y = torch.arange(3)
loss = (torch.nn.functional.cross_entropy(s, y) + torch.nn.functional.cross_entropy(s.T, y)) / 2
loss.backward()
rowp, colp, g = S.softmax(1).numpy(), S.softmax(0).numpy(), (-s.grad).numpy()
print('loss', round(loss.item(), 3), 'grad', np.round(g, 3).tolist())
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
grid(axs[0], rowp, lambda v: f'{v:.3f}', 'Greens', 0, 1, '① 每行做 softmax:图选话\n每行加起来 = 1')
grid(axs[1], colp, lambda v: f'{v:.3f}', 'Oranges', 0, 1, '② 每列做 softmax:话选图\n每列加起来 = 1')
grid(axs[2], g, lambda v: f'{v:+.3f}', 'RdBu_r', -0.35, 0.35, '③ 负梯度:训练往哪推\n正 = 调大,负 = 调小')
li = -np.log(np.diag(rowp)).mean(); lt = -np.log(np.diag(colp)).mean()
fig.text(0.5, -0.02, f'损失 = (行的 −ln 绿框 平均 {li:.3f} + 列的 −ln 绿框 平均 {lt:.3f}) / 2 = {loss.item():.3f}'
         f',瞎猜是 ln 3 = {np.log(3):.3f}', ha='center', fontsize=11.5)
chk(fig); fig.savefig('s2_loss.png'); plt.close(fig)

# ---------- s2_temp:2.3 温度 ----------
Ts = [1, 0.5, 0.1, 0.07, 0.01]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1.15, 1]})
for ax in axs:
    ax.tick_params(labelsize=10.5)
ax = axs[0]; w = 0.26
for k, (c, lab) in enumerate([(GREEN, '话 1(配对)'), (GRAY, '话 2'), (ORG, '话 3')]):
    p = [(S[0] / T).softmax(0)[k].item() for T in Ts]
    ax.bar(np.arange(5) + (k - 1) * w, p, w, color=c, label=lab)
    if k == 0:
        for x, v in enumerate(p): ax.text(x - w, v + 0.02, f'{v:.3f}', ha='center', fontsize=10.5, color=GREEN)
ax.set_xticks(range(5)); ax.set_xticklabels([f'T={T}' for T in Ts], fontsize=10.5)
ax.set_ylim(0, 1.15); ax.set_ylabel('概率', fontsize=11); clean(ax)
ax.legend(fontsize=10.5, frameon=False, loc='upper left', ncol=3)
ax.set_title('第一行 [0.8, 0.3, 0.1] 除以 T 再做 softmax', fontsize=11.5)
ax = axs[1]
Ns = np.array([3, 8, 32, 256, 4096, 32768])
def lmin(T, N): return np.log1p((N - 1) * np.exp(-2 / T))  # 仅用余弦范围推出的下界
for T, c in [(1, RED), (0.07, BLUE)]:
    v = [lmin(T, n) for n in Ns]
    ax.plot(Ns, v, 'o-', color=c, lw=2.2, label=f'T={T}')
    print('lmin T', T, [round(x, 3) for x in v])
ax.plot(Ns, np.log(Ns), '--', color=GRAY, label='瞎猜 ln N')
ax.set_xscale('log'); ax.set_xticks(Ns); ax.set_xticklabels([f'{n:,}' for n in Ns], fontsize=10.5)
i32 = 2; ax.annotate(f'N=32:{lmin(1, 32):.3f}', xy=(32, lmin(1, 32)), xytext=(90, 0.9),
                      fontsize=10.5, color=RED, arrowprops=dict(arrowstyle='->', color=RED))
ax.set_xlabel('一批的对数 N', fontsize=11); ax.set_ylabel('损失', fontsize=11)
ax.legend(fontsize=10.5, frameon=False, loc='upper left'); clean(ax)
ax.set_title('单行损失下界：配对取 1，其余取 −1', fontsize=11.5)
chk(fig); fig.savefig('s2_temp.png'); plt.close(fig)

# ---------- s2_toy:2.4 玩具数据流 ----------
D, DI, DT, E = 16, 32, 24, 16     # 和 toy.py 一致
fig, ax = plt.subplots(figsize=(13, 4.8)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.8); ax.axis('off')
box(ax, 0.1, 1.9, 1.6, 1.0, f'意思 z\n[{D}]', GRAY, fs=10.5, fc='#f3f4f6')
for y, c, M, nm, d, W in [(3.6, BLUE, 'A', '图特征 x', DI, 'W_i'), (1.2, RED, 'B', '文特征 t', DT, 'W_t')]:
    arr(ax, 1.75, 2.4, 2.3, y)
    box(ax, 2.35, y - 0.45, 2.0, 0.9, f'乘固定矩阵 {M}\n+ 噪声', GRAY, fs=10.5, fc='#f3f4f6')
    arr(ax, 4.4, y, 4.85, y)
    box(ax, 4.9, y - 0.45, 1.6, 0.9, f'{nm}\n[{d}]', c, fs=10.5)
    arr(ax, 6.55, y, 7.0, y)
    box(ax, 7.05, y - 0.45, 1.5, 0.9, f'{W}\n[{d},{E}]', c, fs=10.5, fc='#fef9c3')
    arr(ax, 8.6, y, 9.0, y)
    ax.text(9.7, y, f'[{E}]\n除以长度', fontsize=10.5, ha='center', va='center')
arr(ax, 10.3, 3.4, 10.7, 2.75); arr(ax, 10.3, 1.4, 10.7, 2.05)
box(ax, 10.6, 1.9, 2.3, 1.0, 'N×N 相似度表\n→ 2.2 的损失', GREEN, fs=10.5)
ax.text(3.35, -0.05, '灰色:造数据用,模型看不到', fontsize=10.5, ha='center', color='#4b5563')
ax.text(7.8, -0.05, '黄色:要训练的(还有温度)', fontsize=10.5, ha='center', color='#4b5563')
ax.text(5.7, 4.25, '相当于图像编码器的输出', fontsize=10.5, ha='center', color=BLUE)
ax.text(5.7, 0.42, '相当于文本编码器的输出', fontsize=10.5, ha='center', color=RED)
chk(fig); fig.savefig('s2_toy.png'); plt.close(fig)

# ---------- s3_flow:3.1 零样本分类五步 ----------
out = open('../clip_zeroshot.out').read().split('第 0 张')[1]
rows = dict((m[0], (float(m[1]), float(m[2]))) for m in re.findall(r'(\w+)\s+余弦 ([\d.]+)\s+概率 ([\d.]+)', out)[:10])
fig, ax = plt.subplots(figsize=(14, 5.6)); ax.set_xlim(0, 13.9); ax.set_ylim(0, 5.6); ax.axis('off')
box(ax, 0.1, 4.0, 2.4, 1.3, '① 10 个类名套进\n「a photo of a {}.」', RED, fs=10.5)
box(ax, 0.1, 0.5, 2.4, 1.3, 'CIFAR-10 第 0 张\n(一只猫,32×32)', BLUE, fs=10.5)
arr(ax, 2.55, 4.65, 3.0, 4.65); arr(ax, 2.55, 1.15, 3.0, 1.15)
box(ax, 3.05, 4.0, 2.3, 1.3, '② 文本编码器\n+ 投影,除以长度', RED, fs=10.5, fc='#fef2f2')
box(ax, 3.05, 0.5, 2.3, 1.3, '③ 放大到 224×224\n图像编码器 + 投影\n除以长度', BLUE, fs=10.5, fc='#eff6ff')
ax.text(6.1, 4.85, '(10, 512)', fontsize=10.5, ha='center', va='center')
ax.text(6.1, 0.95, '(1, 512)', fontsize=10.5, ha='center', va='center')
arr(ax, 5.4, 4.65, 6.6, 3.2); arr(ax, 5.4, 1.15, 6.6, 2.4)
box(ax, 6.65, 2.2, 1.9, 1.2, '④ 点积\n= 10 个余弦', GREEN, fs=10.5)
arr(ax, 8.6, 2.8, 9.0, 2.8)
box(ax, 9.05, 2.2, 1.7, 1.2, '⑤ ×100\n再 softmax', GREEN, fs=10.5)
arr(ax, 10.8, 2.8, 11.1, 2.8)
show = ['cat', 'dog', 'ship', 'bird']
for x, h in zip([11.35, 12.15, 12.85, 13.45], ['类', '余弦', '×100', '概率']):
    ax.text(x, 4.6, h, fontsize=10.5, ha='center', weight='bold')
for k, c in enumerate(show):
    cs, p = rows[c]
    for x, v in zip([11.35, 12.15, 12.85, 13.45], [c, f'{cs:.4f}', f'{cs*100:.2f}', f'{p:.4f}']):
        ax.text(x, 4.1 - k * 0.5, v, fontsize=10.5, ha='center', color=GREEN if c == 'cat' else '#111827')
ax.text(12.3, 2.0, f'(10 类里取 4 类;\n10 个余弦都在\n{min(v[0] for v in rows.values()):.2f}~{max(v[0] for v in rows.values()):.2f} 之间)',
        fontsize=10.5, ha='center', va='top', color='#4b5563')
chk(fig); fig.savefig('s3_flow.png'); plt.close(fig)
