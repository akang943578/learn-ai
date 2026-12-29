# 对应文章:2.2 改稿时补的 8 张图:g_pix(1.1)、g_embed、g_stride(1.3)、g_cls(1.4)、g_pos(1.5)、g_cifar(2.1、2.4)、g_bias(2.3)、g_roll(3.3)。
# 来源:改稿时新写的画图脚本;图里的数字都由本脚本现算(与 ../toy.py 的手设数一致)。
# 运行:cd fig && python fig_new.py(需要同目录的 base.py、chk.py)。
# 输入:../../2.1-cnn-resnet/cats.npy(CIFAR-10 测试集里的猫,2.1 篇的 get_cats.py 生成);输出 8 张 png。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
import torch, torch.nn.functional as F

def grid(ax, x0, y0, M, s=1.0, fs=11, fc=None, fmt='{:g}', ec='#9ca3af'):
    """左上角在 (x0, y0) 画数字格子,M 是二维列表。"""
    for r, row in enumerate(M):
        for c, v in enumerate(row):
            f = fc(r, c, v) if fc else 'white'
            ax.add_patch(Rectangle((x0 + c * s, y0 - (r + 1) * s), s, s, fc=f, ec=ec, lw=1))
            if v is not None:
                ax.text(x0 + (c + .5) * s, y0 - (r + .5) * s, fmt.format(v), ha='center', va='center', fontsize=fs)

def save(fig, name):
    chk(fig); fig.savefig(name + '.png'); plt.close(fig); print('saved', name)

PC = ['#fecaca', '#bfdbfe', '#bbf7d0', '#fde68a']      # 4 块的底色

# ---------- g_pix(1.1):4×4 小图,按像素 16 个 token,按 2×2 块 4 个 token ----------
fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis('off'); ax.set_aspect('equal')
ax.set_xlim(-0.5, 27.5); ax.set_ylim(-11.6, 2.2)
for k, p in enumerate((1, 2)):
    X = k * 14
    n = 4 // p; T = n * n
    blk = lambda r, c: (r // p) * n + c // p
    ax.text(X + 6.5, 1.5, f'按 {p}×{p} 切:{T} 个 token,分数表 {T}×{T} = {T*T} 格',
            ha='center', fontsize=12.5, weight='bold', color=(RED if p == 1 else BLUE))
    grid(ax, X, 0, [[blk(r, c) for c in range(4)] for r in range(4)], s=1.0, fs=11,
         fc=lambda r, c, v: (PC[v % 4] if p == 2 else '#f3f4f6'))
    ax.text(X + 2, -4.6, '4×4 的小图\n格子里是 token 编号', ha='center', va='top', fontsize=10.5, color='#374151')
    s = 6.0 / T                                          # 分数表画成 6×6 大小
    ax.add_patch(Rectangle((X + 6, -6), 6, 6, fc='#eef2ff' if p == 2 else '#fee2e2', ec='#6b7280', lw=1.2))
    for i in range(1, T):
        ax.plot([X + 6 + i * s] * 2, [-6, 0], color='white' if p == 1 else '#6b7280', lw=0.8)
        ax.plot([X + 6, X + 12], [-i * s] * 2, color='white' if p == 1 else '#6b7280', lw=0.8)
    ax.text(X + 9, -6.5, f'注意力分数表:{T} 行 × {T} 列', ha='center', va='top', fontsize=10.5, color='#374151')
    arr(ax, X + 4.2, -2, X + 5.8, -2)
ax.text(13.5, -8.6, '边长 4 的小图,块边长从 1 变 2,token 数变成 1/4(16 → 4),分数表格子变成 1/16(256 → 16)。',
        ha='center', fontsize=11.5)
ax.text(13.5, -9.8, '224×224 的真图按像素切是 50,176 个 token;按 16×16 块切是 196 个(1.2 小节)。',
        ha='center', fontsize=11.5)
save(fig, 'g_pix')

# ---------- g_embed(1.3):2×2 的块拉平,乘两组权重 ----------
blk = [[0.8, 0.6], [0.2, 0.0]]
v = torch.tensor(blk).flatten()
W = torch.tensor([[1., 1, 0, 0], [1., 0, -1, 0]])
out = (W @ v).tolist()
fig, ax = plt.subplots(figsize=(14, 5.4)); ax.axis('off'); ax.set_aspect('equal')
ax.set_xlim(-0.5, 27); ax.set_ylim(-7.6, 2.4)
ax.text(1, 1.6, '① 一块 2×2 像素', ha='center', fontsize=12, weight='bold')
grid(ax, 0, 1, blk, s=1.0, fs=12, fc=lambda r, c, x: '#e5e7eb')
for (r, c), l in zip([(0, 0), (0, 1), (1, 0), (1, 1)], 'abcd'):
    ax.text(-0.25 if c == 0 else 2.25, 1 - r - 0.5, l, fontsize=11, color=BLUE, weight='bold', ha='center', va='center')
arr(ax, 2.4, 0, 3.8, 0)
ax.text(7, 1.6, '② 按 a b c d 拉成一行', ha='center', fontsize=12, weight='bold')
grid(ax, 5, 0.5, [v.tolist()], s=1.0, fs=12, fc=lambda r, c, x: '#e5e7eb')
for c, l in enumerate('abcd'): ax.text(5 + c + .5, 0.75, l, ha='center', fontsize=10.5, color=BLUE, weight='bold')
ax.text(15.2, 1.6, '③ 每个输出一组权重,对应相乘再相加', ha='center', fontsize=12, weight='bold')
cols = [RED, GREEN]
for i in range(2):
    y = -0.2 - i * 3.2
    ax.text(10.4, y - 0.5, f'输出 {i+1} 的权重', ha='left', va='center', fontsize=11, color=cols[i])
    grid(ax, 13.2, y, [W[i].tolist()], s=1.0, fs=12, fc=lambda r, c, x: '#f9fafb', ec=cols[i])
    terms = ' + '.join(f'{v[j]:g}×' + (f'({W[i, j]:g})' if W[i, j] < 0 else f'{W[i, j]:g}') for j in range(4))
    ax.text(13.2, y - 1.6, f'{terms} = {out[i]:.1f}', fontsize=11, color=cols[i], va='center')
    arr(ax, 17.6, y - 0.5, 20.6, -1.8 - 0 * i + (0.6 if i == 0 else -0.6), c=cols[i])
ax.text(22.6, 1.6, '④ 得到 2 维向量', ha='center', fontsize=12, weight='bold')
grid(ax, 21.6, -0.8, [[round(out[0], 3)], [round(out[1], 3)]], s=1.2, fs=13, fc=lambda r, c, x: '#fef3c7')
ax.text(23.4, -1.4, '上半边多亮', fontsize=10.5, va='center', color=RED)
ax.text(23.4, -2.6, '左列上下差', fontsize=10.5, va='center', color=GREEN)
ax.text(13, -7.2, '真实的 ViT-B/16:一块 768 个数,有 768 组权重(每组 768 个)和 768 个偏置,输出 768 维向量。',
        ha='center', fontsize=11.5)
save(fig, 'g_embed')

# ---------- g_stride(1.3):4×4 图,2×2 核步长 2 走 4 步 = 切 4 块 ----------
img = torch.tensor([[0.8, 0.6, 0.1, 0.3], [0.2, 0.0, 0.5, 0.9],
                    [0.4, 0.4, 0.7, 0.1], [0.6, 0.2, 0.0, 1.0]])
o = F.conv2d(img[None, None], W.view(2, 1, 2, 2), stride=2)[0]      # (2, 2, 2)
fig, ax = plt.subplots(figsize=(14.5, 5.6)); ax.axis('off'); ax.set_aspect('equal')
ax.set_xlim(-0.5, 31); ax.set_ylim(-6.9, 1.9)
col4 = [RED, BLUE, GREEN, ORG]
for st in range(4):
    X = st * 6.3; r0, c0 = divmod(st, 2)
    ax.text(X + 2, 1.3, f'第 {st+1} 步:核在第 {r0*2} 行第 {c0*2} 列', ha='center', fontsize=11, color=col4[st], weight='bold')
    grid(ax, X, 0, img.tolist(), s=1.0, fs=11,
         fc=lambda r, c, x: (PC[st] if (r // 2, c // 2) == (r0, c0) else 'white'))
    ax.add_patch(Rectangle((X + c0 * 2, -r0 * 2 - 2), 2, 2, fc='none', ec=col4[st], lw=3))
    ax.text(X + 2, -4.5, f'块 {st}:输出 ({o[0, r0, c0]:.1f}, {o[1, r0, c0]:.1f})', ha='center', fontsize=11, color=col4[st])
ax.text(27.6, 1.3, '输出排成 2×2', ha='center', fontsize=11, weight='bold')
for ch in range(2):
    grid(ax, 25.6 + ch * 2.2, -0.4, [[round(float(o[ch, r, c]), 2) for c in range(2)] for r in range(2)], s=1.0, fs=10.5,
         fc=lambda r, c, x: PC[r * 2 + c])
    ax.text(26.6 + ch * 2.2, -2.8, f'输出 {ch+1}', ha='center', fontsize=10.5)
ax.text(15, -5.8, '核 2×2、每次挪 2 格:4 个位置正好是 4 块,互不重叠。每个位置用的就是上一张图里那两组权重,',
        ha='center', fontsize=11.5)
ax.text(15, -6.6, '所以卷积的结果和「切块 → 拉平 → 乘矩阵」逐个相等。', ha='center', fontsize=11.5)
save(fig, 'g_stride')

# ---------- g_cls(1.4):[CLS] 拼在最前面,只用它的输出分类 ----------
fig, ax = plt.subplots(figsize=(13, 6.4)); ax.axis('off')
ax.set_xlim(0, 13); ax.set_ylim(0, 6.6)
labs = ['[CLS]', '块 0', '块 1', '块 2', '…', '块 195']
xs = [1.0, 3.0, 4.6, 6.2, 7.6, 9.0]
for x, l in zip(xs, labs):
    if l == '…': ax.text(x, 1.0, '…', ha='center', fontsize=14); ax.text(x, 4.3, '…', ha='center', fontsize=14); continue
    c = PUR if l == '[CLS]' else BLUE
    box(ax, x - 0.6, 0.6, 1.2, 0.8, l, c, fs=11, fc='#f5f3ff' if l == '[CLS]' else 'white')
    box(ax, x - 0.6, 4.0, 1.2, 0.8, ('输出' if l == '[CLS]' else l), c, fs=11, fc='#f5f3ff' if l == '[CLS]' else '#f3f4f6')
ax.add_patch(FancyBboxPatch((0.2, 2.0), 9.6, 1.4, boxstyle='round,pad=0.02,rounding_size=0.1', ec='#6b7280', fc='#f9fafb', lw=1.5))
ax.text(5.0, 2.7, 'Transformer 编码器(注意力:每个格子都能看所有格子)', ha='center', va='center', fontsize=11.5)
for x in xs:
    if x != 7.6: arr(ax, x, 1.45, x, 1.95)
for x in xs[1:]:
    if x != 7.6: arr(ax, x, 3.45, x, 3.95)
for x in xs[1:]:
    if x != 7.6: ax.annotate('', xy=(1.25, 3.95), xytext=(x, 3.45), arrowprops=dict(arrowstyle='-|>', color=PUR, lw=1.2, alpha=0.6))
ax.text(1.0, 0.15, '可学习的 768 个数\n不对应任何像素', ha='center', va='top', fontsize=10.5, color=PUR)
ax.text(6.0, 0.15, '196 块的向量(1.3 得到)', ha='center', va='top', fontsize=10.5, color=BLUE)
arr(ax, 1.0, 4.85, 1.0, 5.4, c=PUR)
box(ax, 0.2, 5.45, 3.2, 0.8, '分类头 → 猫 / 狗 / …', PUR, fs=11)
ax.text(6.6, 5.85, '196 块的输出不用来分类', ha='center', fontsize=11, color='#6b7280')
ax.text(10.3, 2.7, '197 个格子\n= 1 + 196', ha='left', va='center', fontsize=11)
save(fig, 'g_cls')

# ---------- g_pos(1.5):位置向量逐行相加;一维编号和二维格子 ----------
tok = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
pos = torch.tensor([[0.1, 0.2], [0.3, -0.1], [-0.2, 0.0]])
z = (tok + pos)
fig, ax = plt.subplots(figsize=(14, 5.6)); ax.axis('off'); ax.set_aspect('equal')
ax.set_xlim(-2.6, 25); ax.set_ylim(-5.4, 2.2)
r2 = lambda M: [[round(float(x), 2) for x in r] for r in M]
for X, M, t, f in [(0, tok, '普通 token', '#f3f4f6'), (4.4, pos, '位置向量(示例不含 CLS)', '#ede9fe'), (8.8, z, '相加后', '#fef3c7')]:
    ax.text(X + 1, 1.5, t, ha='center', fontsize=11.5, weight='bold')
    grid(ax, X, 1, r2(M), s=1.0, fs=11, fc=lambda r, c, x: f)
ax.text(3.2, -0.5, '+', fontsize=18, ha='center', va='center'); ax.text(7.6, -0.5, '=', fontsize=18, ha='center', va='center')
for i in range(3): ax.text(-0.3, 0.5 - i, f'位置 {i}', ha='right', va='center', fontsize=10.5)
ax.text(5.4, -2.6, '位置 0 和位置 1 的 token 一模一样(都是 1, 0),', ha='center', fontsize=11)
ax.text(5.4, -3.4, f'加上位置向量后变成 ({z[0,0]:.1f}, {z[0,1]:.1f}) 和 ({z[1,0]:.1f}, {z[1,1]:.1f}),模型分得开了。', ha='center', fontsize=11)
X = 16.5
ax.text(X + 2, 1.5, '4×4 的块,编号按读书顺序', ha='center', fontsize=11.5, weight='bold')
grid(ax, X, 1, [[r * 4 + c for c in range(4)] for r in range(4)], s=1.0, fs=11,
     fc=lambda r, c, x: ('#bfdbfe' if x in (1, 4) else ('#fde68a' if x == 0 else 'white')))
ax.text(X + 2, -3.6, '块 0 的正下方是块 4,右边是块 1。\n序列开头有 CLS 时,块 0 用位置表第 1 行(从 0 数)。', ha='center', va='top', fontsize=10.5)
save(fig, 'g_pos')

# ---------- g_cifar(2.1、2.4):CIFAR-10 的猫,4×4 块 64 个,8×8 块 16 个 ----------
cats = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get('CATS', '../../2.1-cnn-resnet/cats.npy')))
im = cats[0]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
axs[0].imshow(im, interpolation='nearest'); axs[0].set_title('CIFAR-10 的一张猫,32×32', fontsize=12)
for ax, p, c in [(axs[1], 4, RED), (axs[2], 8, BLUE)]:
    ax.imshow(im, interpolation='nearest')
    for k in range(0, 33, p):
        ax.axhline(k - 0.5, color='white', lw=1.2); ax.axvline(k - 0.5, color='white', lw=1.2)
    ax.add_patch(Rectangle((-0.5, -0.5), p, p, ec=c, fc='none', lw=2.5))
    n = 32 // p
    ax.set_title(f'patch {p}:{n}×{n} = {n*n} 块,每块 {p}×{p}×3 = {p*p*3} 个数', fontsize=12)
for ax in axs: ax.set_xticks([]); ax.set_yticks([])
save(fig, 'g_cifar')

# ---------- g_bias(2.3):卷积只看附近 vs ViT 第一层就看全部 ----------
fig, axs = plt.subplots(1, 2, figsize=(13, 6.4))
n = 8; ctr = (3, 4)
for ax in axs:
    ax.set_xlim(-0.3, n + 0.3); ax.set_ylim(-1.6, n + 0.9); ax.set_aspect('equal'); ax.axis('off')
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((c, n - 1 - r), 1, 1, fc='white', ec='#d1d5db', lw=1))
ax = axs[0]
for r in range(ctr[0] - 1, ctr[0] + 2):
    for c in range(ctr[1] - 1, ctr[1] + 2):
        ax.add_patch(Rectangle((c, n - 1 - r), 1, 1, fc='#fde68a', ec='#d1d5db', lw=1))
ax.add_patch(Rectangle((ctr[1], n - 1 - ctr[0]), 1, 1, fc=ORG, ec='#d1d5db'))
ax.add_patch(Rectangle((ctr[1] - 1, n - 2 - ctr[0]), 3, 3, fc='none', ec=ORG, lw=3))
ax.set_title('卷积一层:只看 3×3 的邻居(9 格)', fontsize=12.5)
ax.text(n / 2, -0.8, '远处的格子要叠很多层才看得到', ha='center', fontsize=11)
ax = axs[1]
cx, cy = ctr[1] + .5, n - 1 - ctr[0] + .5
for r in range(n):
    for c in range(n):
        if (r, c) != ctr: ax.plot([cx, c + .5], [cy, n - 1 - r + .5], color=BLUE, lw=0.6, alpha=0.5)
ax.add_patch(Rectangle((ctr[1], n - 1 - ctr[0]), 1, 1, fc=BLUE, ec='#d1d5db'))
ax.set_title(f'ViT 第一层:每块直接看全部 {n*n} 块', fontsize=12.5)
ax.text(n / 2, -0.8, '谁和谁有关,要从数据里学', ha='center', fontsize=11)
save(fig, 'g_bias')

# ---------- g_roll(3.3):3 个 token 的 rollout ----------
A1 = np.array([[1., 0, 0], [0, 0, 1], [0, 0, 1]])
A2 = np.array([[0., 1, 0], [0, 1, 0], [0, 0, 1]])
f = lambda A: (A + np.eye(3)) / 2
R = f(A2) @ f(A1)
fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis('off')
ax.set_xlim(-1.2, 13); ax.set_ylim(-0.6, 6.6)
names = ['0 [CLS]', '1', '2']
ys = [0.5, 3.0, 5.5]                       # 输入、第 1 层后、第 2 层后
for li, y in enumerate(ys):
    for t in range(3):
        box(ax, 1 + t * 2.6 - 0.7, y - 0.35, 1.4, 0.7, names[t], PUR if t == 0 else BLUE, fs=11)
for li, (A, y0, y1) in enumerate([(f(A1), ys[0], ys[1]), (f(A2), ys[1], ys[2])]):
    for i in range(3):
        for j in range(3):
            if A[i, j] > 0:
                c = RED if (li, i, j) in ((0, 1, 2), (1, 0, 1)) else GRAY
                ax.annotate('', xy=(1 + i * 2.6, y1 - 0.4), xytext=(1 + j * 2.6, y0 + 0.4),
                            arrowprops=dict(arrowstyle='-|>', color=c, lw=1.3 + 2 * A[i, j]))
                mx = 1 + (i * 0.62 + j * 0.38) * 2.6 + (0.25 if i == j else 0.0)
                ax.text(mx, y0 + (y1 - y0) * 0.62, f'{A[i,j]:g}', fontsize=10.5, color=c, ha='left', va='center',
                        bbox=dict(fc='white', ec='none', pad=0.5))
ax.text(-1.1, ys[0], '输入', fontsize=11, va='center'); ax.text(-1.1, ys[1], '第 1 层后', fontsize=11, va='center')
ax.text(-1.1, ys[2], '第 2 层后', fontsize=11, va='center')
ax.text(7.4, 4.25, '箭头上的数 = 注意力权重\n加上残差(自己指自己 +1)\n再除以 2,每行和为 1', fontsize=10.5, va='center', color='#374151')
ax.text(10.0, 1.8, '各输入到 [CLS] 的路径权重:', fontsize=11.5, weight='bold', ha='left')
for t in range(3):
    ax.text(10.0, 1.1 - t * 0.6, f'token {t}:{R[0, t]:g}', fontsize=11.5, ha='left',
            color=(RED if R[0, t] > 0 and t > 0 else '#111827'))
ax.text(10.0, 5.6, '只看第 2 层:\n[CLS] 对 token 2 是 0', fontsize=11, ha='left', va='center')
ax.text(10.0, 3.2, '红色路径:token 2 → token 1\n→ [CLS],权重 0.5×0.5 = 0.25', fontsize=11, ha='left', va='center', color=RED)
save(fig, 'g_roll')
