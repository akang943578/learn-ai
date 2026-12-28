# 对应文章:2.4、3.1 小节(上传 Colab 用的单文件合并版)。
# 来源:把 1.6 的 gpt_clean.py、moe.py、train_moe.py 合成一个文件,方便 colab run 上传,逻辑相同。
# 运行:colab run --gpu T4 colab_bundle.py 4000,或把内容贴进 Colab 笔记本。
# 输入:tinyshakespeare(自动下载)。T4 上约 11 分钟。
import math, torch, torch.nn as nn, torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """多头因果自注意力(1.4)。d=向量宽度,h=头数,T=最大长度,p=丢弃比例。"""
    def __init__(self, d, h, T, p):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)           # 一次算出 Q、K、V
        self.out = nn.Linear(d, d)               # 把各头拼起来再混合
        self.drop = nn.Dropout(p)
        # 下三角为 1 的掩码:第 i 个词只能看第 0..i 个词
        self.register_buffer("mask", torch.tril(torch.ones(T, T)).view(1, 1, T, T))

    def forward(self, x):                        # x: (批, 长度, d)
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v)]
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)   # 打分
        a = a.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        a = self.drop(F.softmax(a, dim=-1))      # 每行变成概率
        o = (a @ v).transpose(1, 2).reshape(B, T, D)             # 加权平均再拼头
        return self.drop(self.out(o))


class Block(nn.Module):
    """一个块(1.5):Pre-LN,注意力和前馈层各带一条残差。"""
    def __init__(self, d, h, T, p):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, h, T, p)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, T=256, d=384, n_layer=6, n_head=6, p=0.2):
        super().__init__()
        self.T = T
        self.wte = nn.Embedding(vocab, d)        # 字符编号 -> 向量
        self.wpe = nn.Embedding(T, d)            # 位置 -> 向量(学出来的)
        self.drop = nn.Dropout(p)
        self.blocks = nn.ModuleList([Block(d, n_head, T, p) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.wte.weight       # 输出层和词向量表共用一张表(GPT-2 也这样)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):        # idx: (批, 长度) 的字符编号
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))         # (批, 长度, 词表大小)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0, top_k=None, gen=None):
        for _ in range(n):
            logits, _ = self(idx[:, -self.T:])   # 只喂最后 T 个字符
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen)
            idx = torch.cat([idx, nxt], dim=1)
        return idx



class MoE(nn.Module):
    """E 个专家 MLP(d->4d->d),路由器给每个 token 选 k 个。"""
    def __init__(self, d, E=8, k=2):
        super().__init__()
        self.E, self.k = E, k
        self.router = nn.Linear(d, E)
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(E)])

    def forward(self, x):
        B, T, D = x.shape
        x = x.reshape(-1, D)                          # (N, D), N=B*T
        logits = self.router(x)                       # (N, E)
        topv, topi = logits.topk(self.k, dim=-1)      # 每个 token 选 k 个专家
        w = F.softmax(topv, dim=-1)                   # 只在选中的 k 个里做 softmax
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):     # 按专家分组计算
            tok, slot = (topi == e).nonzero(as_tuple=True)  # 哪些 token 选了 e
            if tok.numel() == 0:
                continue
            y = expert(x.index_select(0, tok))        # 只算这些 token
            out.index_add_(0, tok, y * w[tok, slot].unsqueeze(1))  # 加权累加
        # 负载均衡损失的原料(Switch 式): f=分配比例, P=路由概率均值
        P = F.softmax(logits, dim=-1).mean(0)
        f = F.one_hot(topi, self.E).sum(1).float().mean(0) / self.k
        self.aux = self.E * (f.detach() * P).sum()
        self.topi = topi.detach()
        return out.view(B, T, D)


def make_model(vocab, kind, T=64, d=128, L=4, h=4, E=8, k=2):
    m = GPT(vocab, T=T, d=d, n_layer=L, n_head=h, p=0.0)
    if kind != "dense":
        for b in m.blocks:
            b.mlp = MoE(d, E, k)
    return m

import sys, os, time, json, urllib.request, torch
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
KINDS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["dense", "moe", "moe_aux"]
B, T, LR, COEF = 64, 64, 1e-3, 0.01
if not os.path.exists("input.txt"):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/"
        "char-rnn/master/data/tinyshakespeare/input.txt", "input.txt")
text = open("input.txt").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); cut = int(len(data) * 0.9)
train, val = data[:cut], data[cut:]

def batch(d, g):
    ix = torch.randint(len(d) - T - 1, (B,), generator=g)
    x = torch.stack([d[i:i + T] for i in ix]); y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x.to(dev), y.to(dev)

def moes(m): return [b.mlp for b in m.blocks if hasattr(b.mlp, "router")]

@torch.no_grad()
def evaluate(m):
    m.eval(); g = torch.Generator().manual_seed(123); tot = 0
    for _ in range(50):
        x, y = batch(val, g); tot += m(x, y)[1].item()
    m.train(); return tot / 50

@torch.no_grad()
def route_stats(m):
    """验证集切成不重叠的 T 段,统计每层每个专家收到的 token 份数(每 token 选 k 个)。"""
    m.eval(); n = (len(val) - 1) // T
    L = len(moes(m)); cnt = torch.zeros(L, 8); char = torch.zeros(L, len(chars), 8)
    for s in range(0, n, 64):
        ids = range(s, min(s + 64, n))
        x = torch.stack([val[i * T:(i + 1) * T] for i in ids]).to(dev)
        m(x)
        for l, mo in enumerate(moes(m)):
            oh = F.one_hot(mo.topi, 8).sum(1).float().cpu()          # (N, 8)
            cnt[l] += oh.sum(0)
            char[l].index_add_(0, x.reshape(-1).cpu(), oh)
    m.train(); return cnt, char

res = {}
for kind in KINDS:
    torch.manual_seed(0)
    m = make_model(len(chars), "dense" if kind == "dense" else "moe").to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(1)
    total = sum(p.numel() for p in m.parameters())
    emb = m.wte.weight.numel() + m.wpe.weight.numel()
    act = total
    if kind != "dense":
        per_e = sum(p.numel() for p in m.blocks[0].mlp.experts[0].parameters())
        act = total - len(m.blocks) * (8 - 2) * per_e
    curve, share = [], []
    times = []
    for step in range(STEPS + 1):
        if step % max(1, STEPS // 10) == 0:
            curve.append((step, evaluate(m)))
            if kind != "dense":
                c, _ = route_stats(m); share.append((c / c.sum(1, keepdim=True)).max(1).values.tolist())
            print(kind, step, round(curve[-1][1], 4), flush=True)
        if step == STEPS: break
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        x, y = batch(train, g)
        _, loss = m(x, y)
        if kind == "moe_aux":
            loss = loss + COEF * sum(mo.aux for mo in moes(m))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if dev == "cuda": torch.cuda.synchronize()
        times.append(time.time() - t0)
    r = dict(val=curve[-1][1], curve=curve, total=total, active=act,
             ms=1000 * sorted(times)[len(times) // 2], share=share)
    if kind != "dense":
        c, ch = route_stats(m); r["cnt"] = c.tolist(); r["char"] = ch.tolist()
    res[kind] = r
    print(kind, "val", r["val"], "total", total, "active", act, "ms", r["ms"], flush=True)
res["chars"] = chars; res["steps"] = STEPS; res["dev"] = dev
json.dump(res, open(f"moe_res_{dev}.json", "w"))
print("JSON_BEGIN"); print(json.dumps(res)); print("JSON_END")
