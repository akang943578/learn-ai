# 对应文章:第三节 3.3 小节,带 KV 缓存的 GPTKV(1.6 的 GPT 的子类)。
# 来源:文章 3.3 小节的三段代码,原样。
# 运行:在 ai-basics/1.8-inference 下 被 check_kv.py、bench_kv.py 导入
# 输入:1.6 的 gpt_clean.py,用 PYTHONPATH=../1.6-gpt-from-scratch 指过去。
import math, torch, torch.nn.functional as F
from gpt_clean import GPT                        # 1.6 的模型,一行不改


class GPTKV(GPT):
    """在 1.6 的 GPT 上加 KV 缓存。参数和 GPT 完全一样,可以直接装 best.pt。"""

    def attn_kv(self, at, x, cache):             # at: 某一块的注意力层;x: (B, 新字符数, d)
        B, n, D = x.shape
        q, k, v = at.qkv(x).split(D, dim=2)      # 只给新字符算 q、k、v
        q, k, v = [t.view(B, n, at.h, D // at.h).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:                    # 把新的 k、v 接在旧的后面
            k = torch.cat([cache[0], k], dim=2)  # (B, 头数, 已有长度 + n, 每头维度)
            v = torch.cat([cache[1], v], dim=2)
        S = k.size(2)                            # 现在一共有 S 个位置可以看
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // at.h)          # (B, 头数, n, S)
        a = a.masked_fill(at.mask[:, :, S - n:S, :S] == 0, float("-inf"))
        a = F.softmax(a, dim=-1)
        o = (a @ v).transpose(1, 2).reshape(B, n, D)
        return at.out(o), (k, v)

    def forward_kv(self, idx, caches):           # idx: (B, n) 新字符;caches: 每块一份 (K, V) 或 None
        past = 0 if caches[0] is None else caches[0][0].size(2)      # 前面已经存了几个位置
        pos = torch.arange(past, past + idx.size(1), device=idx.device)  # 新字符真正的位置
        x = self.wte(idx) + self.wpe(pos)
        new = []
        for b, c in zip(self.blocks, caches):    # 和 Block.forward 一样的两条残差
            h, c = self.attn_kv(b.attn, b.ln1(x), c)
            x = x + h
            x = x + b.mlp(b.ln2(x))
            new.append(c)
        return self.head(self.ln_f(x)), new      # logits: (B, n, 词表大小)

    @torch.no_grad()
    def generate_kv(self, idx, n, temperature=1.0, top_k=None, gen=None):
        assert idx.size(1) + n <= self.T, "位置表只有 T 行,总长度不能超过 T"
        caches, x = [None] * len(self.blocks), idx  # 第 1 步喂整段开头,之后每步只喂 1 个新字符
        for _ in range(n):
            logits, caches = self.forward_kv(x, caches)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen)
            idx = torch.cat([idx, nxt], dim=1)
            x = nxt
        return idx
