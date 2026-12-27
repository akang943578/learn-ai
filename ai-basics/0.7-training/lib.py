# 对应文章:全篇共用的工具函数(读数据并标准化、建模型、evaluate、train)。第二节的模型定义、第五节的 train/evaluate 都在这里。
# 来源:原始脚本 lib.py。只改了数据目录:原来是写文章时机器上的绝对路径且 download=False,改成 './data'、download=True。
# 运行:不单独运行,demos 里的脚本 import 它。先在本目录 bash get_data.sh。
# 输入:./data/MNIST(get_data.sh 下载)。
import torch, torch.nn as nn, torch.nn.functional as F, torchvision, time, json, math
def get_data(seed=0):
    tr = torchvision.datasets.MNIST('./data', train=True, download=True)
    te = torchvision.datasets.MNIST('./data', train=False, download=True)
    X = tr.data.float().div(255); y = tr.targets
    Xte = te.data.float().div(255); yte = te.targets
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(60000, generator=g)
    tri, vai = perm[:55000], perm[55000:]
    mean, std = X[tri].mean().item(), X[tri].std().item()
    norm = lambda a: ((a - mean) / std).view(len(a), -1)
    return dict(Xtr=norm(X[tri]), ytr=y[tri], Xva=norm(X[vai]), yva=y[vai], Xte=norm(Xte), yte=yte, mean=mean, std=std, raw=X, rawy=y, rawte=Xte)
def make_model(hidden=128, seed=0, p_drop=0.0, depth=1):
    torch.manual_seed(seed)
    layers = []; n_in = 784
    for _ in range(depth):
        layers += [nn.Linear(n_in, hidden), nn.ReLU()]
        if p_drop > 0: layers.append(nn.Dropout(p_drop))
        n_in = hidden
    layers.append(nn.Linear(n_in, 10))
    return nn.Sequential(*layers)
@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()
def train(model, opt, data, epochs, bs=64, seed=0, Xtr=None, ytr=None, log=True):
    Xtr = data['Xtr'] if Xtr is None else Xtr; ytr = data['ytr'] if ytr is None else ytr
    g = torch.Generator().manual_seed(seed)
    hist = dict(train_loss=[], val_loss=[], val_acc=[], train_acc=[], batch_loss=[])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i+bs]
            xb, yb = Xtr[idx], ytr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx); n += len(idx)
            hist['batch_loss'].append(loss.item())
        tl, ta = evaluate(model, Xtr[:5000], ytr[:5000]) if len(Xtr) > 5000 else evaluate(model, Xtr, ytr)
        vl, va = evaluate(model, data['Xva'], data['yva'])
        hist['train_loss'].append(tl); hist['train_acc'].append(ta); hist['val_loss'].append(vl); hist['val_acc'].append(va)
        if log: print(f"epoch {ep+1:2d}  train_loss {tl:.4f}  val_loss {vl:.4f}  val_acc {va:.4f}", flush=True)
    return hist
