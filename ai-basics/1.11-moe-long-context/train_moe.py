# 对应文章:2.3~2.6 小节(三组训练、验证损失、路由分布、字符分工)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python train_moe.py 4000 [dense,moe,moe_aux];文章里的数是 Colab T4 上跑的,输出 moe_res_cuda.json。
# 输入:tinyshakespeare(没有 input.txt 时自动下载)。T4 上约 11 分钟,CPU 上很慢,验证时缩小步数。
import sys, os, time, json, urllib.request, torch
try:
    from moe import MoE, make_model
except ImportError:
    pass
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
