# 对应文章:2.2 第二节(小 ViT 代码、和小 ResNet 对比、patch 4 vs 8)。
# 来源:写文章时的原始脚本;GPU 分配不到,在云服务器 CPU 上跑了缩小版(python train_vit.py 4 10000 2000),输出见 train_vit_cpu.out。
# 运行:python train_vit.py [轮数] [训练图张数] [测试图张数],默认 20 轮、5 万、1 万;有 GPU 用 GPU,没有就用 CPU。
# 输入:无(CIFAR-10 由 torchvision 下载到 ./data)。
import sys, time, json, torch, torch.nn as nn, torch.nn.functional as F
import torchvision

# ---------- 小 ViT(正文 2.1 的代码) ----------
class Block(nn.Module):
    def __init__(s, d, h, m):
        super().__init__(); s.h = h
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, m), nn.GELU(), nn.Linear(m, d))
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)       # 不加因果掩码
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.n2(x))

class ViT(nn.Module):
    def __init__(s, p=4, d=128, depth=6, h=4, m=256, img=32, ncls=10):
        super().__init__()
        n = (img // p) ** 2                                # 块数
        s.patch = nn.Conv2d(3, d, p, stride=p)             # 切块+投影
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        s.blocks = nn.Sequential(*[Block(d, h, m) for _ in range(depth)])
        s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, ncls)
    def forward(s, x):                                     # x: B,3,32,32
        x = s.patch(x).flatten(2).transpose(1, 2)          # B,n,d
        x = torch.cat([s.cls.expand(len(x), -1, -1), x], 1) + s.pos
        x = s.norm(s.blocks(x))
        return s.head(x[:, 0])                             # 只用 CLS

# ---------- 同等参数量的小 ResNet(2.1 风格) ----------
class Res(nn.Module):
    def __init__(s, cin, c, stride):
        super().__init__()
        s.c1 = nn.Conv2d(cin, c, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(c)
        s.c2 = nn.Conv2d(c, c, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(c)
        s.sc = nn.Sequential() if stride == 1 and cin == c else nn.Sequential(
            nn.Conv2d(cin, c, 1, stride, bias=False), nn.BatchNorm2d(c))
    def forward(s, x):
        y = F.relu(s.b1(s.c1(x)))
        return F.relu(s.b2(s.c2(y)) + s.sc(x))

class ResNet(nn.Module):
    def __init__(s, c=52, ncls=10):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, c, 3, 1, 1, bias=False),
                               nn.BatchNorm2d(c), nn.ReLU())
        s.body = nn.Sequential(Res(c, c, 1), Res(c, 2 * c, 2), Res(2 * c, 4 * c, 2))
        s.head = nn.Linear(4 * c, ncls)
    def forward(s, x):
        return s.head(s.body(s.stem(x)).mean((2, 3)))

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
def sync():
    if DEV == 'cuda': torch.cuda.synchronize()

def nparams(m): return sum(p.numel() for p in m.parameters())

# ---------- 数据:整份放进 GPU,增强也在 GPU 上做 ----------
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
def load(dev):
    out = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10('./data', train=train, download=True)
        x = torch.tensor(ds.data).permute(0, 3, 1, 2).float() / 255
        out += [((x - MEAN) / STD).to(dev), torch.tensor(ds.targets).to(dev)]
    return out

def augment(x):                    # 随机平移(补 4 圈 0 再裁 32)+ 左右翻转
    B = len(x); ar = torch.arange(32, device=x.device)
    xp = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (B,), device=x.device)
    ox = torch.randint(0, 9, (B,), device=x.device)
    r = (oy[:, None] + ar)[:, None, :, None].expand(B, 3, 32, 40)
    x = xp.gather(2, r)
    c = (ox[:, None] + ar)[:, None, None, :].expand(B, 3, 32, 32)
    x = x.gather(3, c)
    flip = torch.rand(B, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)

@torch.no_grad()
def acc(model, x, y):
    model.eval(); ok = 0
    for i in range(0, len(x), 1000):
        with torch.autocast(DEV, torch.float16, enabled=DEV == 'cuda'):
            ok += (model(x[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
    model.train(); return ok / len(x)

def train(name, model, data, epochs, bs=256, lr=1e-3):
    xtr, ytr, xte, yte = data
    dev = xtr.device; model.to(dev)
    steps = epochs * (len(xtr) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    sub = torch.randperm(len(xtr), device=dev)[:len(xte)]   # 量训练集准确率,张数同测试集
    print(f'{name} params {nparams(model):,}', flush=True)
    tstep = []; log = {'params': nparams(model), 'tr': [], 'te': []}
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(xtr), device=dev); tot = 0; n = 0
        sync(); t0 = time.time()
        for i in range(len(xtr) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = augment(xtr[idx]), ytr[idx]
            with torch.autocast(DEV, torch.float16, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step(); tot += loss.item(); n += 1
        sync(); dt = time.time() - t0
        tstep.append(dt / n * 1000)
        tr, te = acc(model, xtr[sub], ytr[sub]), acc(model, xte, yte)
        log['tr'].append(tr); log['te'].append(te)
        print(f'{name} ep {ep:2d} loss {tot/n:.3f} tr {tr:.4f} '
              f'te {te:.4f} {dt:.1f}s', flush=True)
    ms = sorted(tstep[1:])[len(tstep[1:]) // 2]
    print(f'{name} done ms/step {ms:.1f}', flush=True)
    log['ms'] = round(ms, 1); return log

if __name__ == '__main__':
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
    nte = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    torch.manual_seed(0)
    dev = DEV
    print(torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu', flush=True)
    data = load(dev); data[0], data[1] = data[0][:ntr], data[1][:ntr]
    data[2], data[3] = data[2][:nte], data[3][:nte]
    print('train', tuple(data[0].shape), 'test', tuple(data[2].shape))
    t0 = time.time(); res = {}
    for name, mk in [('vit4', lambda: ViT(p=4)), ('vit8', lambda: ViT(p=8)),
                     ('resnet', lambda: ResNet())]:
        torch.manual_seed(0)
        res[name] = train(name, mk(), data, epochs)
    print(f'total {time.time()-t0:.0f}s')
    for k, v in res.items():               # 结果 json,每个模型一行
        print('JSON', json.dumps({k: v}, separators=(',', ':')))
    json.dump(res, open('result.json', 'w'))
