# 对应文章:2.1 小节(MoE 层、按专家分组的代码)、2.3 小节(负载均衡损失的原料),3.1 的实验用它。
# 来源:写文章时的原始脚本;GPT 从 ../1.6-gpt-from-scratch/gpt_clean.py 导入,路径改成相对。
# 运行:被 train_moe.py、time_cpu.py 导入,不单独运行。
# 输入:无。
import sys, os
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '1.6-gpt-from-scratch'))
from gpt_clean import GPT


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
