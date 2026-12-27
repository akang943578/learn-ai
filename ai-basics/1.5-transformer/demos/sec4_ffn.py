# 对应文章:第四节前馈层:4.3 手算小前馈层、4.4 合并两层/拟合 sin(2x)/GELU 表和近似误差、4.5 参数账/激活分布/单元表、4.6 「不看别的词」。
# 来源:原始脚本 b_exp.py。改动:删掉一行加本机包路径的 sys.path;结果文件从绝对路径改为写到当前目录。计算没改。
# 运行:在 1.5-transformer 目录下 python demos/sec4_ffn.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、transformers。输出:屏幕打印,另写 b_results.json、b_act.npy(不提交)。
# 第四节(前馈层)的全部实验。输出写到 b_results.json,作图脚本 b_figs.py 读它。
import json, math, torch, torch.nn as nn, numpy as np
from transformers import GPT2LMHeadModel
import transformers.activations as A
torch.manual_seed(0)
R = {}

# 1. 手算小例子:2 维 -> 4 维 -> 2 维,权重全部手工设
x = torch.tensor([2., 1.])
W1 = torch.tensor([[1., 0., 1., -1.],
                   [0., 1., 1., 1.]])          # (2,4)
b1 = torch.tensor([0., 0., -1., 0.])
W2 = torch.tensor([[1., 0.],
                   [0., 1.],
                   [1., -1.],
                   [1., 1.]])                  # (4,2)
b2 = torch.tensor([0., 0.5])
h = x @ W1 + b1
a_relu = torch.relu(h)
a_gelu = nn.functional.gelu(h)
R['toy'] = dict(h=h.tolist(), relu=a_relu.tolist(), out_relu=(a_relu @ W2 + b2).tolist(),
                out_linear=(h @ W2 + b2).tolist(), gelu=a_gelu.tolist(),
                out_gelu=(a_gelu @ W2 + b2).tolist())

# 2. GELU / ReLU / tanh 近似版
xs = torch.tensor([-3., -2., -1., -0.5, 0., 0.5, 1., 2., 3.])
Phi = 0.5 * (1 + torch.erf(xs / math.sqrt(2)))
R['act_table'] = dict(x=xs.tolist(), Phi=Phi.tolist(), gelu=nn.functional.gelu(xs).tolist(),
                      gelu_tanh=A.ACT2FN['gelu_new'](xs).tolist(), relu=torch.relu(xs).tolist())
g = torch.linspace(-6, 6, 120001, dtype=torch.float64)
exact = nn.functional.gelu(g); approx = A.ACT2FN['gelu_new'](g)
d = (exact - approx).abs()
R['gelu_maxdiff'] = dict(maxdiff=d.max().item(), at=g[d.argmax()].item())
gg = torch.linspace(-6, 6, 120001)
gl = nn.functional.gelu(gg)
R['gelu_min'] = dict(min=gl.min().item(), at=gg[gl.argmin()].item())

# 3. 加载 GPT-2,看配置和激活函数
m = GPT2LMHeadModel.from_pretrained('gpt2', attn_implementation='eager').eval()
cfg = m.config
R['cfg'] = dict(n_inner=cfg.n_inner, n_embd=cfg.n_embd, act=cfg.activation_function,
                act_module=type(m.transformer.h[0].mlp.act).__name__)
mlp0 = m.transformer.h[0].mlp
R['shapes'] = {k: list(v.shape) for k, v in mlp0.state_dict().items()}
ffn = sum(p.numel() for p in mlp0.parameters())
ffn_all = sum(p.numel() for b in m.transformer.h for p in b.mlp.parameters())
total = sum(p.numel() for p in m.parameters())
R['params'] = dict(ffn_layer=ffn, ffn_all=ffn_all, total=total, frac=ffn_all / total,
                   manual=768 * 3072 + 3072 + 3072 * 768 + 768)

# 句子
import tiktoken
enc = tiktoken.get_encoding('gpt2')
sent = 'The cat sat on the mat because it was tired.'
ids = enc.encode(sent)
toks = [enc.decode([i]) for i in ids]
R['tokens'] = toks
L = 5  # 第 6 层(从 1 数)
cap = {}
blk = m.transformer.h[L]
hs = [blk.ln_2.register_forward_hook(lambda mod, i, o: cap.__setitem__('mlp_in', o.detach())),
      blk.mlp.act.register_forward_hook(lambda mod, i, o: cap.__setitem__('act', o.detach())),
      blk.mlp.register_forward_hook(lambda mod, i, o: cap.__setitem__('mlp_out', o.detach())),
      blk.ln_1.register_forward_hook(lambda mod, i, o: cap.__setitem__('attn_in', o.detach()))]
with torch.no_grad():
    m(torch.tensor([ids]))
for h_ in hs: h_.remove()

# 4. "不看别的词":改掉其他位置的输入,看第 p 个位置的输出
p = toks.index(' it')
R['pos_it'] = p
with torch.no_grad():
    X = cap['mlp_in'].clone()
    X2 = X.clone(); mask = torch.ones(len(ids), dtype=bool); mask[p] = False
    X2[0, mask] = torch.randn_like(X2[0, mask]) * X.std()
    y1 = blk.mlp(X); y2 = blk.mlp(X2)
    mlp_diff_p = (y1[0, p] - y2[0, p]).abs().max().item()
    mlp_diff_other = (y1[0, mask] - y2[0, mask]).abs().max().item()
    Xa = cap['attn_in'].clone(); Xa2 = Xa.clone()
    Xa2[0, mask] = torch.randn_like(Xa2[0, mask]) * Xa.std()
    a1 = blk.attn(Xa)[0]; a2 = blk.attn(Xa2)[0]
    attn_diff_p = (a1[0, p] - a2[0, p]).abs().max().item()
    # 再验证:逐个位置单独算,和整句一起算一样
    sep = torch.stack([blk.mlp(X[:, t:t+1])[0, 0] for t in range(len(ids))])
    sep_diff = (sep - y1[0]).abs().max().item()
R['indep'] = dict(mlp_diff_p=mlp_diff_p, mlp_diff_other=mlp_diff_other,
                  attn_diff_p=attn_diff_p, sep_vs_joint=sep_diff,
                  mlp_out_absmax_p=y1[0, p].abs().max().item())

# 5. 去掉激活函数后,两层线性合成一层(用真实第 6 层权重)
with torch.no_grad():
    Wfc, bfc = blk.mlp.c_fc.weight, blk.mlp.c_fc.bias        # (768,3072),(3072,)
    Wpr, bpr = blk.mlp.c_proj.weight, blk.mlp.c_proj.bias    # (3072,768),(768,)
    Xd = X[0].double()
    two = (Xd @ Wfc.double() + bfc.double()) @ Wpr.double() + bpr.double()
    Wm = Wfc.double() @ Wpr.double(); bm = bfc.double() @ Wpr.double() + bpr.double()
    one = Xd @ Wm + bm
    withact = blk.mlp(X)[0].double()
R['merge'] = dict(Wm_shape=list(Wm.shape), maxdiff=(two - one).abs().max().item(),
                  withact_vs_one=(withact - one).abs().max().item(),
                  out_absmax=two.abs().max().item(), withact_absmax=withact.abs().max().item(),
                  withact_absmax_excl0=withact[1:].abs().max().item(), diff_excl0=(withact[1:]-one[1:]).abs().max().item())

# 6. 真实激活分布(GELU 之后)
act = cap['act'][0]          # (11,3072)
R['act_stats'] = dict(shape=list(act.shape), n=act.numel(),
                      frac_neg=(act < 0).float().mean().item(),
                      frac_pos=(act > 0).float().mean().item(),
                      frac_small=(act.abs() < 0.1).float().mean().item(),
                      frac_gt1=(act > 1).float().mean().item(),
                      min=act.min().item(), max=act.max().item(),
                      median=act.median().item())
per_tok = []
for t in range(len(ids)):
    v = act[t]
    per_tok.append(dict(tok=toks[t], frac_pos=(v > 0).float().mean().item(),
                        frac_gt1=(v > 1).float().mean().item(), max=v.max().item(),
                        argmax=int(v.argmax())))
R['per_tok'] = per_tok
# 每个词最活跃的那个单元,看它在其他词上的值
units = []
for t in range(1, len(ids)):   # 跳过第 0 个词(GPT-2 首个位置的激活往往特别大,单独说明)
    u = per_tok[t]['argmax']
    if u not in units: units.append(u)
R['units'] = units
R['unit_table'] = act[:, units].tolist()
R['tok0'] = dict(max=per_tok[0]['max'], argmax=per_tok[0]['argmax'])
np.save('b_act.npy', act.numpy())

# 7. 拟合弯曲曲线:只用线性层 vs 加 ReLU vs 加 GELU
xs_t = torch.linspace(-3, 3, 200).unsqueeze(1)
ys_t = torch.sin(2 * xs_t)
fits = {}
for name, actf in [('linear', nn.Identity()), ('relu', nn.ReLU()), ('gelu', nn.GELU())]:
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(1, 32), actf, nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for step in range(3000):
        loss = ((net(xs_t) - ys_t) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        fits[name] = dict(loss=((net(xs_t) - ys_t) ** 2).mean().item(), pred=net(xs_t).squeeze().tolist())
# 对照:直接用最小二乘求最优直线
Xls = torch.cat([xs_t, torch.ones_like(xs_t)], 1).double()
sol = torch.linalg.lstsq(Xls, ys_t.double()).solution
fits['best_line_loss'] = ((Xls @ sol - ys_t.double()) ** 2).mean().item()
fits['x'] = xs_t.squeeze().tolist(); fits['y'] = ys_t.squeeze().tolist()
R['fit'] = fits

json.dump(R, open('b_results.json', 'w'), ensure_ascii=False, indent=1)
show = {k: v for k, v in R.items() if k not in ('fit', 'unit_table', 'per_tok')}
print(json.dumps(show, ensure_ascii=False, indent=1))
print({k: (v['loss'] if isinstance(v, dict) else v) for k, v in fits.items() if k not in ('x', 'y')})
for r in per_tok: print(r)
print('unit_table', np.round(np.array(R['unit_table']), 2))
