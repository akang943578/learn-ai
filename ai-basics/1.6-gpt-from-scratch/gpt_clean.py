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
