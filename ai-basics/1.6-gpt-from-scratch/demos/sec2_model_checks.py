# 对应文章:第二节 2.1 形状、2.5 参数账、2.6 初始化对比(含 200 步训练)、2.7 dropout、2.8 generate 流程。
# 来源:写文章时的原始脚本 exp_b.py,原样保留。文章里这几小节的代码块都摘自它。
# 运行:在 1.6-gpt-from-scratch 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec2_model_checks.py
# 输入:input.txt。输出:屏幕打印,另写 res_b.json(作图用的数,不提交)。2 核 CPU 上约 7 分钟。
"""第二节的实验:形状、参数账、初始化、dropout、generate 流程。云服务器 CPU 上运行。"""
import math, json, torch, torch.nn as nn, torch.nn.functional as F
from data_clean import chars, encode, decode, get_batch
import gpt_clean
from gpt_clean import GPT

R = {}
torch.manual_seed(1337)                      # 和 train.py 相同的种子
m = GPT(len(chars)).eval()                   # eval:先关掉 dropout,只看形状
g = torch.Generator().manual_seed(0)
x, y = get_batch("train", 2, 8, gen=g)
print("x[0] =", repr(decode(x[0].tolist())), x[0].tolist())
print("x[1] =", repr(decode(x[1].tolist())))

# ---------- 1. 每一步的形状 ----------
print("\n== 1. 每一步的形状(B=2, T=8)==")
with torch.no_grad():
    B, T = x.shape
    print("idx            ", tuple(x.shape))
    te = m.wte(x); pe = m.wpe(torch.arange(T))
    print("wte(idx)       ", tuple(te.shape))
    print("wpe(arange(T)) ", tuple(pe.shape))
    h = m.drop(te + pe)
    print("相加 + dropout ", tuple(h.shape))
    at = m.blocks[0].attn
    z = m.blocks[0].ln1(h)
    print("块1 ln1        ", tuple(z.shape))
    qkv = at.qkv(z); print("块1 qkv        ", tuple(qkv.shape))
    q, k, v = qkv.split(384, dim=2); print("split 后 q     ", tuple(q.shape))
    q, k, v = [t.view(B, T, 6, 64).transpose(1, 2) for t in (q, k, v)]
    print("分头后 q       ", tuple(q.shape))
    a = (q @ k.transpose(-2, -1)) / math.sqrt(64); print("打分 a         ", tuple(a.shape))
    a = a.masked_fill(at.mask[:, :, :T, :T] == 0, float("-inf"))
    a = F.softmax(a, dim=-1); print("softmax 后     ", tuple(a.shape))
    o = a @ v; print("a @ v          ", tuple(o.shape))
    o = o.transpose(1, 2).reshape(B, T, 384); print("拼回           ", tuple(o.shape))
    o = at.out(o); print("out            ", tuple(o.shape))
    for i, b in enumerate(m.blocks):
        h = b(h)
        print(f"块{i+1} 输出      ", tuple(h.shape))
    h = m.ln_f(h); print("ln_f           ", tuple(h.shape))
    lg = m.head(h); print("head(logits)   ", tuple(lg.shape))
    lg2, loss = m(x, y)
    print("和 forward 一致", torch.allclose(lg, lg2), " loss", round(loss.item(), 4))
    print("mask 左上 5x5:\n", at.mask[0, 0, :5, :5].int())
    print("第1个头、第1段的注意力权重前 4 行(保留 3 位):\n", a[0, 0, :4, :4].numpy().round(3))
    R["attn_w"] = a[0, 0].numpy().tolist()

# ---------- 2. 参数账 ----------
print("\n== 2. 参数账 ==")
num = lambda mod: sum(p.numel() for p in mod.parameters())
b0 = m.blocks[0]
for name, mod in [("wte", m.wte), ("wpe", m.wpe), ("块1.ln1", b0.ln1), ("块1.attn.qkv", b0.attn.qkv),
                  ("块1.attn.out", b0.attn.out), ("块1.ln2", b0.ln2), ("块1.mlp[0]", b0.mlp[0]),
                  ("块1.mlp[2]", b0.mlp[2]), ("一个块", b0), ("6 个块", m.blocks), ("ln_f", m.ln_f), ("head", m.head)]:
    print(f"{name:12s} {num(mod):>11,}")
tot = num(m)
print("全部(parameters() 去重)", f"{tot:,}")
print("head.weight 和 wte.weight 是同一块内存:", m.head.weight.data_ptr() == m.wte.weight.data_ptr())
print("如果 head 不共享,要多", f"{65*384:,}", "个,总数会是", f"{tot+65*384:,}")
print("mask 是 buffer 不是参数,大小", tuple(b0.attn.mask.shape), "个数", f"{b0.attn.mask.numel():,}")
R["params"] = tot

# ---------- 3. 初始化 ----------
print("\n== 3. 初始化:std 0.02 与 PyTorch 默认 ==")
gb = torch.Generator().manual_seed(123)
batches = [get_batch("train", 8, 256, gen=gb) for _ in range(4)]
def init_stats(model):
    model.eval(); ls, sd, pm = [], [], []
    with torch.no_grad():
        for xb, yb in batches:
            lg, l = model(xb, yb); ls.append(l.item()); sd.append(lg.std().item())
            pm.append(F.softmax(lg, -1).max(-1).values.mean().item())
    return sum(ls)/len(ls), sum(sd)/len(sd), sum(pm)/len(pm)
res = {}
for seed in (1337, 1):
    torch.manual_seed(seed); a1 = init_stats(GPT(65))
    orig = GPT._init; GPT._init = lambda self, mod: None       # 跳过 std 0.02,用各层自带的默认初始化
    torch.manual_seed(seed); md = GPT(65); a2 = init_stats(md)
    GPT._init = orig
    res[seed] = (a1, a2)
    print(f"种子 {seed}: std0.02 损失 {a1[0]:.4f} logits 标准差 {a1[1]:.4f} 最大概率均值 {a1[2]:.4f} | "
          f"默认 损失 {a2[0]:.4f} logits 标准差 {a2[1]:.4f} 最大概率均值 {a2[2]:.4f}")
print("wte 权重标准差:默认", round(md.wte.weight.std().item(), 4))
print("ln 65 =", round(math.log(65), 4))
R["init"] = {str(k): v for k, v in res.items()}
# logits 分布,给作图用
torch.manual_seed(1337); m02 = GPT(65).eval()
GPT._init = lambda self, mod: None; torch.manual_seed(1337); mdf = GPT(65).eval(); GPT._init = orig
with torch.no_grad():
    xb, yb = batches[0]
    R["lg02"] = m02(xb[:1], yb[:1])[0][0, -1].tolist()
    R["lgdf"] = mdf(xb[:1], yb[:1])[0][0, -1].tolist()
    R["p02"] = F.softmax(m02(xb[:1])[0][0, -1], -1).tolist()
    R["pdf"] = F.softmax(mdf(xb[:1])[0][0, -1], -1).tolist()

# 默认初始化下训练 200 步 vs std 0.02 训练 200 步(小批,CPU)
print("\n== 3b. 两种初始化各训练 200 步(B=8, T=32, lr 1e-3, AdamW)==")
curves = {}
for tag in ("std0.02", "默认"):
    if tag == "默认": GPT._init = lambda self, mod: None
    torch.manual_seed(1337); mm = GPT(65, T=32); GPT._init = orig
    opt = torch.optim.AdamW(mm.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
    gg = torch.Generator().manual_seed(7); c = []
    for s in range(201):
        xb, yb = get_batch("train", 8, 32, gen=gg)
        _, l = mm(xb, yb); c.append(l.item())
        if s == 200: break
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0); opt.step()
    curves[tag] = c
    print(tag, "第0步", round(c[0], 4), "第50步", round(c[50], 4), "第100步", round(c[100], 4),
          "第200步", round(c[200], 4), "最后10步平均", round(sum(c[-10:]) / 10, 4))
R["curves"] = curves

# ---------- 4. dropout ----------
print("\n== 4. dropout ==")
drops = [n for n, mod in m.named_modules() if isinstance(mod, nn.Dropout)]
print("nn.Dropout 模块个数", len(drops), drops[:4], "...")
torch.manual_seed(0)
d = nn.Dropout(0.2); d.train()
t = torch.ones(10)
print("train 模式 Dropout(0.2)(全 1):", d(t).tolist())
d.eval(); print("eval 模式:", d(t).tolist())
torch.manual_seed(0); big = nn.Dropout(0.2).train()(torch.ones(100000))
print("10 万个 1:变 0 的比例", round((big == 0).float().mean().item(), 4), "平均值", round(big.mean().item(), 4))
torch.manual_seed(1337); md2 = GPT(65)
xb, yb = batches[0]
with torch.no_grad():
    md2.train(); outs_tr = [md2(xb, yb) for _ in range(3)]
    md2.eval(); outs_ev = [md2(xb, yb) for _ in range(3)]
print("train() 连算 3 次损失:", [round(o[1].item(), 4) for o in outs_tr])
print("eval()  连算 3 次损失:", [round(o[1].item(), 4) for o in outs_ev])
print("train 两次 logits 最大差", round((outs_tr[0][0] - outs_tr[1][0]).abs().max().item(), 4),
      " eval 两次最大差", (outs_ev[0][0] - outs_ev[1][0]).abs().max().item())
R["drop_tr"] = [o[1].item() for o in outs_tr]; R["drop_ev"] = [o[1].item() for o in outs_ev]
# 嵌入后 dropout 的样子:第一段第 0 个位置前 12 个数
with torch.no_grad():
    e = md2.wte(xb[:1, :1]) + md2.wpe(torch.arange(1))
    torch.manual_seed(5); md2.train(); e_tr = md2.drop(e)
    print("嵌入前 12 个数   ", e[0, 0, :12].numpy().round(4).tolist())
    print("train 下 drop 后 ", e_tr[0, 0, :12].numpy().round(4).tolist())
    R["emb"] = e[0, 0, :24].tolist(); R["emb_tr"] = e_tr[0, 0, :24].tolist()

# ---------- 5. generate 流程 ----------
print("\n== 5. generate 流程(未训练的模型,只看形状)==")
torch.manual_seed(1337); mg = GPT(65).eval()
idx = torch.tensor([encode("ROMEO:")])
gen = torch.Generator().manual_seed(0)
with torch.no_grad():
    for step in range(3):
        cond = idx[:, -mg.T:]
        lg, _ = mg(cond)
        last = lg[:, -1, :] / 1.0
        p = F.softmax(last, dim=-1)
        nxt = torch.multinomial(p, 1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        print(f"第{step+1}步 喂入 {tuple(cond.shape)} logits {tuple(lg.shape)} 取最后 {tuple(last.shape)} "
              f"抽到 {nxt.item()} {repr(chars[nxt.item()])} idx 变成 {tuple(idx.shape)}")
    long = torch.randint(65, (1, 300), generator=gen)
    print("300 个字符时实际喂入", tuple(long[:, -mg.T:].shape))
    try:
        mg(long)
    except Exception as ex:
        print("直接喂 300 个报错:", type(ex).__name__, str(ex)[:60])
    out = mg.generate(torch.tensor([encode("ROMEO:")]), 20, gen=torch.Generator().manual_seed(0))
    print("未训练模型 generate 20 个:", repr(decode(out[0].tolist())))
    # top_k=3 那两行在做什么
    lg = torch.tensor([[2.0, 1.0, 0.5, 3.0, -1.0]])
    kth = torch.topk(lg, 3).values[:, -1:]
    print("top_k 例子:logits", lg.tolist(), "第3大", kth.tolist(), "屏蔽后", lg.masked_fill(lg < kth, float('-inf')).tolist())
    print("softmax", F.softmax(lg.masked_fill(lg < kth, float('-inf')), -1).numpy().round(4).tolist())

json.dump(R, open("res_b.json", "w"))
