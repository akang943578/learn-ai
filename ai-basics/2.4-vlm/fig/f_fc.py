# 对应文章:改稿时补的 4 张图:s1_ideas(1.1)、s1_fc(1.2)、s2_mask(2.3)、s3_shapes(3.3)。
# 来源:改稿时补的画图脚本;图里的数都在本脚本里算出,或取自 tpl.out、vlm_cpu.out。
# 运行:cd fig 后 python f_fc.py(需要 torch、transformers 和 matplotlib)。
# 输入:../coco1000.jpg;输出 s1_ideas.png、s1_fc.png、s2_mask.png、s3_shapes.png。
from base import *
from chk import chk
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

img = Image.open('../coco1000.jpg').convert('RGB')
W0, H0 = img.size

# ---- s1_ideas:三种办法各变成多少个 token ----
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
cap = 'A group of kids posing for a picture on a tennis court.'
n_cap = len(tok(cap)['input_ids'])          # 想法 ①:一句描述
n_pix = 336 * 336                           # 想法 ②:每个像素一个 token
n_enc = (336 // 14) ** 2                    # 想法 ③:LLaVA-1.5 的 576
ctx = 32768                                 # Qwen2.5-1.5B 上下文上限
fig, ax = plt.subplots(figsize=(10, 4.4))
labs = ['① 先写成一句描述', '③ 视觉编码器的向量', '② 每个像素一个 token']
vals = [n_cap, n_enc, n_pix]
cols = [GRAY, GREEN, RED]
ys = np.arange(3)[::-1]
ax.barh(ys, vals, color=cols, height=0.55)
notes = [f'{n_cap} 个 token:短,但没写人数、帽子',
         f'{n_enc} 个:够短,每块图都有一个向量',
         f'{n_pix:,} 个(336×336):超过上下文上限']
for y, v, t in zip(ys, vals, notes):
    ax.text(v * 1.25, y, t, va='center', fontsize=11)
ax.axvline(ctx, color=PUR, ls='--', lw=1.6)
ax.text(ctx * 0.9, 2.55, f'上下文上限 {ctx:,}', color=PUR, fontsize=11,
        ha='right')
ax.set_xscale('log'); ax.set_xlim(5, 3e7); ax.set_ylim(-0.6, 2.9)
ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=11)
ax.set_xlabel('交给 LLM 的 token 数(对数刻度)', fontsize=11); clean(ax)
chk(fig); fig.savefig('s1_ideas.png'); plt.close(fig)

# ---- s1_fc:全连接层 2->3,再接 GELU 和 3->4 ----
x = torch.tensor([1.0, 2.0])
W1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
W2 = torch.tensor([[1.0, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 2]])
h = W1 @ x; g = F.gelu(h); y = W2 @ g
fig, ax = plt.subplots(figsize=(12, 5.4)); ax.axis('off')
ax.set_xlim(-0.6, 10.6); ax.set_ylim(-0.9, 5.3)
X0, X1, X2, X3 = 0.6, 3.6, 6.4, 9.4
pin = [(X0, 3.4), (X0, 1.4)]
phid = [(X1, 4.2), (X1, 2.4), (X1, 0.6)]
pgel = [(X2, 4.2), (X2, 2.4), (X2, 0.6)]
pout = [(X3, 4.5), (X3, 3.1), (X3, 1.7), (X3, 0.3)]
def node(p, t, c):
    ax.add_patch(plt.Circle(p, 0.36, ec=c, fc='white', lw=2, zorder=3))
    ax.text(p[0], p[1], t, ha='center', va='center', fontsize=11, zorder=4)
for i, q in enumerate(phid):
    for j, p in enumerate(pin):
        w = W1[i, j].item()
        c = GRAY if w == 0 else (BLUE if w > 0 else RED)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=1.6, zorder=1)
for i, q in enumerate(pout):
    for j, p in enumerate(pgel):
        w = W2[i, j].item()
        c = GRAY if w == 0 else (BLUE if w > 0 else RED)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=1.6, zorder=1)
for q, p in zip(phid, pgel):
    arr(ax, q[0] + 0.4, q[1], p[0] - 0.4, p[1], c=ORG)
for p, v in zip(pin, x.tolist()): node(p, f'{v:g}', GREEN)
for p, v in zip(phid, h.tolist()): node(p, f'{v:g}', BLUE)
for p, v in zip(pgel, g.tolist()): node(p, f'{v:.3f}', ORG)
for p, v in zip(pout, y.tolist()): node(p, f'{v:.3f}', PUR)
ax.text(5.0, 4.55, 'GELU', ha='center', fontsize=11, color=ORG)
for xx, t in [(X0, '输入 2 个数'), (X1, '全连接①\n3 个输出'),
              (X2, '过 GELU'), (X3, '全连接②\n4 个输出')]:
    ax.text(xx, -0.75, t, ha='center', fontsize=11)
ax.text(2.1, 5.0, f'2×3 = {W1.numel()} 条线,每条一个权重',
        ha='center', fontsize=10.5, color='#374151')
ax.text(7.9, 5.0, f'3×4 = {W2.numel()} 条线', ha='center', fontsize=10.5,
        color='#374151')
ax.text(-0.5, 4.75, '蓝线:权重为正\n红线:权重为负\n灰线:权重为 0',
        fontsize=10.5, va='top', color='#374151')
chk(fig); fig.savefig('s1_fc.png'); plt.close(fig)

# ---- s2_mask:第二阶段一条样本里,哪些位置算损失 ----
segs = [('系统提示', 3, False), ('<image>\n576 个图像向量', 7, False),
        ('第 1 问', 3, False), ('第 1 答\n+ 结束符', 3.2, True),
        ('第 2 问', 3, False), ('第 2 答\n+ 结束符', 3.2, True)]
fig, ax = plt.subplots(figsize=(12, 3.0)); ax.axis('off')
xx = 0
for name, w, on in segs:
    c = GREEN if on else GRAY
    ax.add_patch(FancyBboxPatch((xx + 0.05, 0.6), w - 0.1, 1.2,
                 boxstyle='round,pad=0.02,rounding_size=0.1', ec=c,
                 fc='#f0fdf4' if on else '#f3f4f6', lw=2))
    ax.text(xx + w / 2, 1.2, name, ha='center', va='center', fontsize=11)
    ax.text(xx + w / 2, 0.25, '算损失' if on else '-100,不算',
            ha='center', fontsize=11, color=GREEN if on else '#6b7280')
    xx += w
ax.set_xlim(-0.2, xx + 0.2); ax.set_ylim(0, 2.2)
ax.text(0, 2.05, '一条样本拼成的序列(示意,方块长短不按 token 数比例)',
        fontsize=11, color='#374151')
chk(fig); fig.savefig('s2_mask.png'); plt.close(fig)

# ---- s3_shapes:3.3 里一张图的形状一路怎么变 ----
Hr, Wr = smart_resize(H0, W0, factor=28, min_pixels=3136,
                      max_pixels=448 * 448)
gh, gw = Hr // 14, Wr // 14
n_patch = gh * gw; n_tok = n_patch // 4
fig = plt.figure(figsize=(13, 5.6))
ax0 = fig.add_axes([0.0, 0.08, 0.36, 0.84])
im = np.asarray(img.resize((Wr, Hr)))
ax0.imshow(im)
for k in range(0, Hr + 1, 14): ax0.axhline(k - .5, color='white', lw=0.4)
for k in range(0, Wr + 1, 14): ax0.axvline(k - .5, color='white', lw=0.4)
ax0.add_patch(Rectangle((14 * 10 - .5, 14 * 6 - .5), 28, 28, fill=False,
                        ec=RED, lw=2.2))
ax0.set_xticks([]); ax0.set_yticks([])
ax0.set_title(f'{W0}×{H0} 缩到 {Wr}×{Hr},切成 14×14 的块\n'
              f'{gh} 行 × {gw} 列 = {n_patch} 块;红框是合并成 1 个 token 的 2×2',
              fontsize=11)
ax = fig.add_axes([0.38, 0.0, 0.62, 1.0]); ax.set_xlim(0, 10)
ax.set_ylim(0, 7); ax.axis('off')
steps = [(f'ViT(眼睛)\n每块一个向量', f'{n_patch} × 1280', BLUE, '#eff6ff'),
         (f'相邻 2×2 拼起来', f'{n_tok} × {4 * 1280}', GRAY, 'white'),
         (f'两层 MLP(翻译)', f'{n_tok} × 1536', ORG, '#fff7ed'),
         (f'换掉 {n_tok} 个 image_pad', f'序列 {n_tok} + 29 = {n_tok + 29}',
          PUR, '#f5f3ff')]
for i, (a, b, c, fc) in enumerate(steps):
    yy = 5.6 - i * 1.6
    box(ax, 0.3, yy, 4.2, 1.1, a, c, fs=11, fc=fc)
    ax.text(5.0, yy + 0.55, b, va='center', fontsize=12, color='#111827')
    if i < 3: arr(ax, 2.4, yy, 2.4, yy - 0.5)
ax.text(5.0, 6.55, '形状(行数 × 每行的数)', fontsize=11, color='#374151')
chk(fig); fig.savefig('s3_shapes.png'); plt.close(fig)
print('s1_ideas', n_cap, n_enc, n_pix, ctx)
print('s3_shapes', Wr, Hr, gh, gw, n_patch, n_tok, n_tok + 29)
