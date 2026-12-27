# 对应文章:第二节「为什么需要:一个 50 层的实验」和第三节末尾「再看没有 LN 会怎样」(50 层小网络拟合 sin(2x))。
# 来源:原始脚本 toy_deep.py,原样。
# 运行:在 1.5-transformer 目录下 python demos/sec2_toy_deep.py
# 输入:无。输出:屏幕打印,另写 toy_deep.json(作图用,不提交)。单线程,整理时在 2 核 CPU 上约 2 分钟(写文章时机器更忙,约 6 分钟)。
import torch, torch.nn as nn, json, math
torch.set_num_threads(1)
W, L = 64, 50
class Net(nn.Module):
    def __init__(s, resid, act="tanh", ln=False, seed=0):
        torch.manual_seed(seed)
        super().__init__()
        s.inp = nn.Linear(1, W); s.out = nn.Linear(W, 1)
        s.layers = nn.ModuleList(nn.Linear(W, W) for _ in range(L))
        s.lns = nn.ModuleList(nn.LayerNorm(W) for _ in range(L)) if ln else None
        s.resid, s.act = resid, (torch.tanh if act == "tanh" else torch.relu)
    def forward(s, x, rec=None):
        h = s.inp(x)
        for i, lin in enumerate(s.layers):
            u = s.lns[i](h) if s.lns is not None else h
            f = s.act(lin(u))
            h = h + f if s.resid else f
            if rec is not None: rec.append((h.std().item(), u.std().item()))
        return s.out(h)
torch.manual_seed(123)
X = torch.linspace(-3, 3, 256).unsqueeze(1); Y = torch.sin(2 * X)
def probe(net):
    rec = []; out = net(X, rec); loss = ((out - Y) ** 2).mean(); loss.backward()
    g = [l.weight.grad.norm().item() for l in net.layers]
    net.zero_grad(); return rec, g, loss.item()
def train(net, steps=600, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr); hist = []
    for t in range(steps):
        loss = ((net(X) - Y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return hist
R = {}
for act in ["tanh", "relu"]:
    for resid in [False, True]:
        k = f"{act}_{'res' if resid else 'plain'}"
        rec, g, l0 = probe(Net(resid, act))
        R[k] = dict(std=[r[0] for r in rec], grad=g, loss0=l0)
        print(k, "std L1,10,25,50:", [round(rec[i][0], 4) for i in (0, 9, 24, 49)], "grad L1, L50:", f"{g[0]:.3e}", f"{g[-1]:.3e}", "loss0", round(l0, 3))
for act in ["tanh"]:
    for resid in [False, True]:
        k = f"{act}_{'res' if resid else 'plain'}"
        h = train(Net(resid, act)); R[k]["train"] = h
        print(k, "loss at 0,100,300,599:", [round(h[i], 4) for i in (0, 100, 300, 599)])
# LN experiment: residual + relu, with/without pre-LN
for ln in [False, True]:
    k = f"relu_res_{'preln' if ln else 'noln'}"
    rec, g, l0 = probe(Net(True, "relu", ln=ln))
    R[k] = dict(std=[r[0] for r in rec], branch_in_std=[r[1] for r in rec], grad=g, loss0=l0)
    print(k, "stream std L1,10,25,50:", [round(rec[i][0], 3) for i in (0, 9, 24, 49)], "branch-in std L1,25,50:", [round(rec[i][1], 3) for i in (0, 24, 49)], "loss0", f"{l0:.3e}")
    h = train(Net(True, "relu", ln=ln)); R[k]["train"] = h
    print(k, "loss at 0,100,300,599:", [f"{h[i]:.4g}" for i in (0, 100, 300, 599)])
json.dump(R, open("toy_deep.json", "w"))
