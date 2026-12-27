# 对应文章:第十一节「完整代码(精简版)」。
# 来源:文章第十一节的代码块,原样(会把 MNIST 下载到 ./data)。写文章时运行的 short.py 只差数据目录和 download=False。
# 运行:在 0.7-training 下 python demos/sec11_full_code.py。不需要 lib.py。
# 输入:联网下载 MNIST,或先 bash get_data.sh。云服务器 2 核 CPU 上约 1 分钟。
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

# 1. 数据
tr = torchvision.datasets.MNIST('./data', train=True, download=True)
te = torchvision.datasets.MNIST('./data', train=False, download=True)
X, y = tr.data.float().div(255), tr.targets
perm = torch.randperm(60000, generator=torch.Generator().manual_seed(0))
tri, vai = perm[:55000], perm[55000:]
mean, std = X[tri].mean(), X[tri].std()
norm = lambda a: ((a - mean) / std).view(len(a), -1)
Xtr, ytr, Xva, yva = norm(X[tri]), y[tri], norm(X[vai]), y[vai]
Xte, yte = norm(te.data.float().div(255)), te.targets

# 2. 模型和优化器
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)

@torch.no_grad()
def evaluate(X, y):
    model.eval()
    logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()

# 3. 训练循环
for epoch in range(10):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i+64]
        loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    print(epoch + 1, evaluate(Xva, yva))

# 4. 最后,只考一次测试集
print("测试集:", evaluate(Xte, yte))
