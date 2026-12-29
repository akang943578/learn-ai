# 对应文章:2.1 第二节(从零写 CNN,在 CIFAR-10 上训练):2.2 模型结构、2.3 和同等参数量 MLP 的对比、2.4 错例。
# 来源:写文章时的原始脚本;文中结果是云服务器 CPU 上的缩小版(python train_cnn.py 3 10000)。
# 运行:python train_cnn.py [轮数,默认 20] [训练图张数,默认全部];有 GPU 自动用。
# 输入:data/train.npz、test.npz(prep_npz.py 生成),没有就用 torchvision 下载;输出 cnn_result.json、cnn_small.pt。
import json, os, time, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision

torch.manual_seed(0); np.random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']

class DS:  # 本地缓存的 npz(云服务器 CPU 缩小版用),否则 torchvision 下载
    def __init__(self, f):
        with np.load(f) as d:
            self.data = d['x']
            self.targets = d['y'].tolist()
    def __len__(self): return len(self.data)
if os.path.exists('data/train.npz'):
    tr = DS('data/train.npz'); te = DS('data/test.npz')
else:
    tr = torchvision.datasets.CIFAR10('data', train=True, download=True)
    te = torchvision.datasets.CIFAR10('data', train=False, download=True)
if len(sys.argv) > 2:
    n_train = int(sys.argv[2])
    if n_train < 1:
        raise ValueError('训练图张数必须大于 0')
    tr.data = tr.data[:n_train]
    tr.targets = tr.targets[:n_train]
def to_t(ds):  # uint8 (N,32,32,3) -> float (N,3,32,32),整份放进显存
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).float() / 255
    return x.to(dev), torch.tensor(ds.targets).to(dev)
xtr, ytr = to_t(tr); xte, yte = to_t(te)
mean = xtr.mean((0, 2, 3), keepdim=True); std = xtr.std((0, 2, 3), keepdim=True)
norm = lambda x: (x - mean) / std

def augment(x):  # 随机左右翻转 + 四周补 4 像素后随机裁回 32x32
    flip = torch.rand(x.size(0), device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4))
    i, j = np.random.randint(0, 9, 2)
    return xp[:, :, i:i + 32, j:j + 32]

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                         nn.BatchNorm2d(cout), nn.ReLU())

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            block(3, 32), block(32, 32), nn.MaxPool2d(2),    # 32x16x16
            block(32, 64), block(64, 64), nn.MaxPool2d(2),   # 64x8x8
            block(64, 128), nn.MaxPool2d(2),                 # 128x4x4
            nn.AdaptiveAvgPool2d(1), nn.Flatten())           # 128
        self.fc = nn.Linear(128, 10)
    def forward(self, x):
        return self.fc(self.f(x))

def mlp(h):
    return nn.Sequential(nn.Flatten(), nn.Linear(3072, h), nn.ReLU(),
                         nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 10))

nparam = lambda m: sum(p.numel() for p in m.parameters())
cnn = SmallCNN()
P = nparam(cnn)
h = next(h for h in range(8, 4000) if nparam(mlp(h + 1)) > P)  # 参数量最接近且不超过 CNN
models = {'cnn': cnn, 'mlp_same': mlp(h), 'mlp_big': mlp(1024)}

# 每层形状和参数量
shapes = []; x = torch.zeros(1, 3, 32, 32)
for name, m in list(cnn.f.named_children()) + [('fc', cnn.fc)]:
    x = m(x); shapes.append([name, type(m).__name__, list(x.shape[1:]),
                             nparam(m)])
print('gpu', torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu')
print('params cnn', P, 'mlp_same h', h, nparam(models['mlp_same']),
      'mlp_big', nparam(models['mlp_big']))

EPOCHS, BS = (int(sys.argv[1]) if len(sys.argv) > 1 else 20), 256
@torch.no_grad()
def evaluate(m, x, y):
    m.eval(); loss = 0; correct = 0; preds = []
    for k in range(0, len(x), 1000):
        out = m(norm(x[k:k + 1000]))
        loss += F.cross_entropy(out, y[k:k + 1000], reduction='sum').item()
        p = out.argmax(1); correct += (p == y[k:k + 1000]).sum().item()
        preds.append(out.softmax(1))
    return loss / len(x), correct / len(x), torch.cat(preds)

res = {'classes': CLASSES, 'shapes': shapes, 'epochs': EPOCHS, 'bs': BS,
       'gpu': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu',
       'mean': mean.flatten().tolist(), 'std': std.flatten().tolist()}
for name, m in models.items():
    torch.manual_seed(0); m.to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    steps = EPOCHS * ((len(xtr) + BS - 1) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1 if name == 'cnn'
                                              else 0.02, total_steps=steps)
    hist = []; t0 = time.time()
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(xtr), device=dev)
        tl = 0; tc = 0
        for k in range(0, len(xtr), BS):
            idx = perm[k:k + BS]; xb = norm(augment(xtr[idx])); yb = ytr[idx]
            out = m(xb); loss = F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
        if dev == 'cuda': torch.cuda.synchronize()
        el = time.time() - t0
        vl, va, _ = evaluate(m, xte, yte)
        hist.append([ep + 1, tl / len(xtr), tc / len(xtr), vl, va, el])
        print(f'{name:8s} ep{ep+1:2d} tl {tl/len(xtr):.3f} ta {tc/len(xtr):.3f}'
              f' vl {vl:.3f} va {va:.3f} t {el:.0f}s')
    res[name] = {'params': nparam(m), 'hist': hist, 'time': time.time() - t0}
    if name == 'mlp_same': res[name]['h'] = h

# CNN 的混淆矩阵和错例
_, acc, prob = evaluate(cnn, xte, yte)
pred = prob.argmax(1)
cm = torch.zeros(10, 10, dtype=torch.long)
for t, p in zip(yte.cpu(), pred.cpu()): cm[t, p] += 1
res['cm'] = cm.tolist()
res['per_class_acc'] = (cm.diag().float() / cm.sum(1)).tolist()
wrong = (pred != yte).nonzero().flatten()
conf = prob[wrong, pred[wrong]]
top = wrong[conf.argsort(descending=True)[:24]].cpu()  # 最自信的错
res['errors'] = [{'idx': int(i), 'true': int(yte[i]), 'pred': int(pred[i]),
                  'p': float(prob[i, pred[i]]),
                  'img': te.data[int(i)].tolist()} for i in top]
cat = [i for i in range(len(te)) if te.targets[i] == 3][:8]
res['cat_probs'] = [{'idx': i, 'prob': prob[i].tolist()} for i in cat]
# 样本网格:每类前 8 张训练图
res['samples'] = {c: [tr.data[i].tolist() for i in
                      [j for j, t in enumerate(tr.targets) if t == c][:8]]
                  for c in range(10)}
OUT = '/kaggle/working/' if os.path.isdir('/kaggle/working') else ''
json.dump(res, open(OUT + 'cnn_result.json', 'w'))
torch.save(cnn.cpu().state_dict(), OUT + 'cnn_small.pt')
print('done acc', acc)
