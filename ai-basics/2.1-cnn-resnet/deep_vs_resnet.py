# 对应文章:2.1 第三节(3.1 plain 越深越差、3.2 各层梯度范数、3.5 ResNet-20 vs ResNet-56)。
# 来源:写文章时的原始脚本,文中结果在 Kaggle 免费 T4 上跑(数据路径 /kaggle/working/data);一次训练 plain-20、plain-56、ResNet-20、ResNet-56。
# 运行:Kaggle 上 kaggle kernels push -p 本目录(用 kernel-metadata.json);在有 CUDA 的机器上运行 python deep_vs_resnet.py 8。
# 输入:CIFAR-10(自动下载并保留)。输出:训练记录和 res.json;Kaggle 写到 /kaggle/working,其他环境写到当前目录的 resnet_run。
import sys, time, json
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

torch.manual_seed(0)
dev = 'cuda'
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
BS = 128
work_dir = Path('/kaggle/working')
if not work_dir.is_dir():
    work_dir = Path('resnet_run')

# ---- 数据:整个 CIFAR-10 放进显存,在 GPU 上做随机裁剪和翻转 ----
def load(train):
    ds = torchvision.datasets.CIFAR10(work_dir / 'data', train=train, download=True)
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).float().div(255)
    y = torch.tensor(ds.targets)
    return x.to(dev), y.to(dev)
xtr, ytr = load(True); xte, yte = load(False)
mean = xtr.mean((0, 2, 3), keepdim=True); std = xtr.std((0, 2, 3), keepdim=True)
xtr = (xtr - mean) / std; xte = (xte - mean) / std

def augment(x):
    n = x.shape[0]
    x = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (n,), device=dev); j = torch.randint(0, 9, (n,), device=dev)
    idx = torch.arange(32, device=dev)
    rows = (i[:, None] + idx)[:, None, :, None].expand(n, 3, 32, 40)
    cols = (j[:, None] + idx)[:, None, None, :].expand(n, 3, 32, 32)
    x = x.gather(2, rows).gather(3, cols)   # 每张图随机裁一个 32×32
    flip = torch.rand(n, device=dev) < 0.5
    x[flip] = x[flip].flip(3)
    return x

# ---- 模型:He 等 2015 第 4.2 节的 CIFAR 结构,6n+2 层,通道 16/32/64 ----
class Block(nn.Module):
    def __init__(self, cin, cout, stride, residual):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.residual = residual
        self.short = nn.Identity()
        if residual and (stride != 1 or cin != cout):   # 形状不一致:1×1 卷积对齐
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(self, x):
        out = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        if self.residual:
            out = out + self.short(x)      # y = F(x) + x
        return F.relu(out)

class Net(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        n = (depth - 2) // 6
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        layers, cin = [], 16
        for cout, stride in [(16, 1), (32, 2), (64, 2)]:
            for k in range(n):
                layers.append(Block(cin, cout, stride if k == 0 else 1, residual)); cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, 10)
    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(x.mean((2, 3)))

def conv_weights(m):   # 主路上的 3×3 卷积,按从输入到输出的顺序;不含 1×1 近路
    return [p for name, p in m.named_parameters() if p.dim() == 4 and p.shape[-1] == 3]

@torch.no_grad()
def test_acc(m):
    m.eval(); ok = 0
    for k in range(0, 10000, 1000):
        with torch.autocast('cuda', torch.float16):
            ok += (m(xte[k:k+1000]).argmax(1) == yte[k:k+1000]).sum().item()
    m.train(); return ok / 100

def run(depth, residual):
    torch.manual_seed(0)
    m = Net(depth, residual).to(dev).to(memory_format=torch.channels_last)
    nparam = sum(p.numel() for p in m.parameters())
    steps_per = 50000 // BS; total = EPOCHS * steps_per
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=total, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler()
    convs = conv_weights(m)
    grad_sum = torch.zeros(len(convs)); grad_n = 0; grad0 = None
    hist = []; step_loss = []; t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(50000, device=dev)
        lsum = torch.zeros((), device=dev); wrong = torch.zeros((), device=dev); seen = 0
        for s in range(steps_per):
            idx = perm[s*BS:(s+1)*BS]
            x = augment(xtr[idx]).contiguous(memory_format=torch.channels_last); y = ytr[idx]
            with torch.autocast('cuda', torch.float16):
                out = m(x); loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if ep == 0 and s < 100:        # 前 100 步记录每层梯度范数
                g = torch.stack([c.grad.float().norm() for c in convs]).cpu()
                if torch.isfinite(g).all():     # 跳过 fp16 溢出被丢弃的步
                    if grad0 is None: grad0 = g.tolist()
                    grad_sum += g; grad_n += 1
            scaler.step(opt); scaler.update(); sched.step()
            lsum += loss.detach().float() * len(y); seen += len(y)
            wrong += (out.argmax(1) != y).sum()
            if s % 39 == 0: step_loss.append(round(loss.item(), 4))
        torch.cuda.synchronize()
        h = dict(ep=ep+1, loss=round(lsum.item()/seen, 4), err=round(100*wrong.item()/seen, 2),
                 test=test_acc(m), sec=round(time.time()-t0, 1))
        hist.append(h)
        print(f"{'res' if residual else 'plain'}-{depth} ep{h['ep']:2d} "
              f"loss {h['loss']:.3f} err {h['err']:5.2f}% "
              f"test {h['test']:5.2f}% {h['sec']:6.1f}s", flush=True)
    # 训练结束后,用训练集(不增强、eval 模式)再测一次训练误差
    m.eval(); wrong = 0
    with torch.no_grad(), torch.autocast('cuda', torch.float16):
        for k in range(0, 50000, 1000):
            wrong += (m(xtr[k:k+1000]).argmax(1) != ytr[k:k+1000]).sum().item()
    m.train()
    return dict(depth=depth, residual=residual, params=nparam, hist=hist,
                step_loss=step_loss, train_err_clean=round(wrong/500, 2),
                grad_step0=[round(v, 5) for v in grad0],
                grad_avg100=[round(v, 5) for v in (grad_sum/grad_n).tolist()],
                sec=round(time.time()-t0, 1))

print('gpu', torch.cuda.get_device_name(0), 'epochs', EPOCHS, flush=True)
res = []
for depth, residual in [(20, False), (56, False), (20, True), (56, True)]:
    res.append(run(depth, residual))
for r in res:
    name = f"{'res' if r['residual'] else 'plain'}-{r['depth']}"
    print(f"{name:9s} params {r['params']:7d} trainerr {r['train_err_clean']:5.2f}% "
          f"test {r['hist'][-1]['test']:5.2f}% {r['sec']:6.1f}s")
print('JSON:' + json.dumps(res))
with (work_dir / 'res.json').open('w') as f:
    json.dump(res, f)
