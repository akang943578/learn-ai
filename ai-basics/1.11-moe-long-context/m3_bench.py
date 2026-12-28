# 对应文章:3.2、3.3 小节(MoE 为什么反而变慢;前馈层测速和整模型每步耗时)。
# 来源:写文章时的原始脚本;MoE 朴素写法同 moe.py,GPT 从 ../1.6-gpt-from-scratch/gpt_clean.py 导入。
# 运行:colab run --gpu T4 m3_bench.py(没有本仓库时脚本会自己 git clone);CPU 上加参数 small 跑缩小版。
# 输入:无(随机输入,不需要数据)。T4 上约 3 分钟。
import sys, os, time, subprocess, statistics, torch, torch.nn as nn, torch.nn.functional as F

g16 = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "..", "1.6-gpt-from-scratch")
if not os.path.exists(os.path.join(g16, "gpt_clean.py")):          # Colab 上没有仓库就拉一份
    if not os.path.exists("learn-ai"):
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/akang943578/learn-ai"], check=True)
    g16 = os.path.join("learn-ai", "ai-basics", "1.6-gpt-from-scratch")
sys.path.insert(0, g16)
from gpt_clean import GPT

dev = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = len(sys.argv) > 1 and sys.argv[1] == "small"
dt = torch.float16 if dev == "cuda" else torch.float32
E, K = 8, 2


def ffn(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))


class MoE(nn.Module):
    """E 个专家(d->4d->d),每个 token 选 K 个。
    loop=朴素逐专家循环(同 moe.py);pad=按专家排好、补齐到同样行数,一次 bmm 算完 8 个专家。"""
    def __init__(self, d, how="loop"):
        super().__init__()
        self.how = how
        self.router = nn.Linear(d, E)
        self.experts = nn.ModuleList([ffn(d, 4 * d) for _ in range(E)])
        if how == "pad":                                 # 8 个专家的权重预先叠成一块
            self.W1 = nn.Parameter(torch.randn(E, d, 4 * d) * 0.02)
            self.b1 = nn.Parameter(torch.zeros(E, 1, 4 * d))
            self.W2 = nn.Parameter(torch.randn(E, 4 * d, d) * 0.02)
            self.b2 = nn.Parameter(torch.zeros(E, 1, d))
            del self.experts

    @torch.no_grad()
    def copy_from(self, m):                              # 拿朴素版的权重,用来核对两种写法结果一样
        self.router.load_state_dict(m.router.state_dict())
        self.W1.copy_(torch.stack([ex[0].weight.t() for ex in m.experts]))
        self.b1.copy_(torch.stack([ex[0].bias for ex in m.experts]).unsqueeze(1))
        self.W2.copy_(torch.stack([ex[2].weight.t() for ex in m.experts]))
        self.b2.copy_(torch.stack([ex[2].bias for ex in m.experts]).unsqueeze(1))

    def forward(self, x):
        shp = x.shape
        x = x.reshape(-1, shp[-1])
        topv, topi = self.router(x).topk(K, dim=-1)
        w = F.softmax(topv, dim=-1)
        if self.how == "loop":
            out = torch.zeros_like(x)
            for e, ex in enumerate(self.experts):
                tok, slot = (topi == e).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                out.index_add_(0, tok, ex(x.index_select(0, tok)) * w[tok, slot].unsqueeze(1))
            return out.view(shp)
        # pad:按专家排序,每个专家补齐到同一行数 C,再用一次批量矩阵乘算 8 个专家
        N, D = x.shape
        e_of = topi.reshape(-1)                          # (N*K,) 每个名额去哪个专家
        order = e_of.argsort()
        cnt = torch.bincount(e_of, minlength=E)
        C = int(cnt.max())
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(N * K, device=x.device) - start[e_of[order]]   # 在本专家里的行号
        buf = x.new_zeros(E, C, D)
        tok = order // K
        buf[e_of[order], pos] = x[tok]
        y = torch.bmm(F.gelu(torch.bmm(buf, self.W1) + self.b1), self.W2) + self.b2
        out = torch.zeros_like(x)
        out.index_add_(0, tok, y[e_of[order], pos] * w.reshape(-1)[order].unsqueeze(1))
        return out.view(shp)


def timeit(f, n=10, warm=3):
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); f()
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return statistics.median(ts)


print("dev", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "dtype", dt)

# 一、只测前馈层(前向,不求梯度)
N = 1024 if SMALL else 16384
ds = [64, 128] if SMALL else [128, 512, 1024, 2048]
print(f"part1 FFN forward, tokens={N}, ms, median of 10")
print(f"{'d':>5} {'small':>8} {'moe':>8} {'moe_bmm':>8} {'big':>8}"
      f" {'moe/sm':>7} {'moe/big':>7}")
torch.manual_seed(0)
with torch.no_grad():
    for d in ds:
        x = torch.randn(N, d, device=dev, dtype=dt)
        a = ffn(d, 4 * d).to(dev, dt)
        b = MoE(d, "loop").to(dev, dt)
        bp = MoE(d, "pad").to(dev, dt); bp.copy_from(b)
        c = ffn(d, 32 * d).to(dev, dt)
        err = (b(x) - bp(x)).abs().max().item()
        ta, tb, tbp, tc = (timeit(lambda m=m: m(x)) for m in (a, b, bp, c))
        cnt = torch.bincount(b.router(x).topk(K, -1).indices.reshape(-1), minlength=E)
        print(f"{d:>5} {ta:8.2f} {tb:8.2f} {tbp:8.2f} {tc:8.2f} {tb/ta:7.2f} {tb/tc:7.2f}")
        print(f"      diff {err:.0e} rows min {int(cnt.min())}"
              f" max {int(cnt.max())} avg {N*K//E}")
        del x, a, b, bp, c
        if dev == "cuda": torch.cuda.empty_cache()

# 二、旧稿的整模型:每步耗时(前向+反向+AdamW,float32,同旧稿),只测 25 步
print("part2 GPT train step, d=128 L=4 T=64 B=64, ms")
vocab, Bt, T = 65, 64, 64
for kind in ["dense", "moe", "moe_bmm", "big_dense"]:
    torch.manual_seed(0)
    m = GPT(vocab, T=T, d=128, n_layer=4, n_head=4, p=0.0)
    for blk in m.blocks:
        if kind == "moe": blk.mlp = MoE(128, "loop")
        if kind == "moe_bmm": blk.mlp = MoE(128, "pad")
        if kind == "big_dense": blk.mlp = ffn(128, 4 * 128 * E)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    idx = torch.randint(0, vocab, (Bt, T), device=dev)

    def step():
        _, loss = m(idx, idx)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    ms = timeit(step, n=3 if SMALL else 25, warm=2 if SMALL else 5)
    tot = sum(p.numel() for p in m.parameters())
    print(f"{kind:>9} params {tot:>9,} step {ms:7.2f}")
