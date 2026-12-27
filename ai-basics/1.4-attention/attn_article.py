# 对应文章:第五节「完整代码:约 30 行」,单头 attention 函数和 MultiHead 类。
# 来源:文章第五节的代码块,也是写文章时的原始脚本 attn_article.py,两者逐字一致,原样。
# 运行:本文件只定义函数和类,不打印东西。demos/ 里的脚本 import 它,运行方法见 README。
import math, torch, torch.nn.functional as F

def attention(Q, K, V, causal=False):
    """Q, K, V: (..., 个数, d)。返回 (输出, 注意力权重)。"""
    d = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)      # 每个 query 和每个 key 的相似度
    if causal:                                           # 因果掩码:禁止看后面的词
        T = scores.shape[-1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    w = F.softmax(scores, dim=-1)                        # 每行变成加起来等于 1 的权重
    return w @ V, w                                      # 用权重对 V 做加权平均

class MultiHead(torch.nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = torch.nn.Linear(d_model, 3 * d_model) # 一次算出 Q、K、V
        self.out = torch.nn.Linear(d_model, d_model)     # 把各个头的结果拼起来再混合
    def forward(self, x, causal=True):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        # (B, T, D) -> (B, 头, T, 每头的维度)
        q, k, v = [t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v)]
        o, w = attention(q, k, v, causal)
        o = o.transpose(1, 2).reshape(B, T, D)           # 把头拼回去
        return self.out(o), w
